#pragma once

#include <cstdio>
#include <exception>
#include <string>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <vector>
#elif defined(__APPLE__) || defined(__linux__)
#include <cerrno>
#include <memory>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <unistd.h>
#ifdef __APPLE__
#include <spawn.h>
#include <sys/wait.h>
#else
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <dirent.h>
#include <dlfcn.h>
#include <execinfo.h>
#include <iterator>
#include <limits.h>
#include <thread>
#include <sys/syscall.h>
#include <sys/socket.h>
#endif
#endif

namespace caliper_test {
namespace {

#ifdef _WIN32
bool dump_thread_stacks() {
    // CDB is optional. Noninvasive attach with -pvr leaves the target running.
    std::wstring command = L"cdb.exe -pvr -pd -sins -netsyms:no -cf NUL -c \"~* k; q\" -p " +
                           std::to_wstring(GetCurrentProcessId());
    SIZE_T bytes = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &bytes);
    std::vector<unsigned char> storage(bytes);
    STARTUPINFOEXW startup{};
    startup.StartupInfo.cb = sizeof(startup);
    startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    startup.lpAttributeList = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(storage.data());
    if (!InitializeProcThreadAttributeList(startup.lpAttributeList, 1, 0, &bytes)) return false;

    SECURITY_ATTRIBUTES inherit{sizeof(inherit), nullptr, TRUE};
    HANDLE input = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                               &inherit, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    HANDLE reader = nullptr;
    HANDLE writer = nullptr;
    HANDLE handles[] = {input, nullptr};
    PROCESS_INFORMATION process{};
    bool started = false;
    if (input != INVALID_HANDLE_VALUE && CreatePipe(&reader, &writer, nullptr, 0)) {
        handles[1] = writer;
        startup.StartupInfo.hStdInput = input;
        startup.StartupInfo.hStdOutput = startup.StartupInfo.hStdError = writer;
        started = SetHandleInformation(writer, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT) &&
                  UpdateProcThreadAttribute(startup.lpAttributeList, 0,
                                            PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                                            handles, sizeof(handles), nullptr, nullptr) &&
                  CreateProcessW(nullptr, command.data(), nullptr, nullptr, TRUE,
                                 CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT,
                                 nullptr, nullptr, &startup.StartupInfo, &process);
    }
    DeleteProcThreadAttributeList(startup.lpAttributeList);
    if (writer) CloseHandle(writer);
    if (input != INVALID_HANDLE_VALUE) CloseHandle(input);
    if (!started) {
        if (reader) CloseHandle(reader);
        return false;
    }

    CloseHandle(process.hThread);
    char buffer[4096];
    DWORD count = 0;
    while (ReadFile(reader, buffer, sizeof(buffer), &count, nullptr) && count > 0)
        std::fwrite(buffer, 1, count, stderr);
    CloseHandle(reader);
    DWORD status = 1;
    const bool ok = WaitForSingleObject(process.hProcess, INFINITE) == WAIT_OBJECT_0 &&
                    GetExitCodeProcess(process.hProcess, &status) && status == 0;
    CloseHandle(process.hProcess);
    return ok;
}
#elif defined(__APPLE__)
bool log_tool(const char* const argv[]) {
    // The sampler can suspend the observer. Use a file for the output.
    std::unique_ptr<FILE, decltype(&std::fclose)> output(std::tmpfile(), &std::fclose);
    if (!output) return false;
    const int fd = fileno(output.get());
    if (fcntl(fd, F_SETFD, FD_CLOEXEC) != 0) return false;

    posix_spawn_file_actions_t actions;
    if (posix_spawn_file_actions_init(&actions) != 0) return false;
    posix_spawnattr_t attributes;
    if (posix_spawnattr_init(&attributes) != 0) {
        posix_spawn_file_actions_destroy(&actions);
        return false;
    }

    bool ready = posix_spawn_file_actions_adddup2(&actions, fd, STDOUT_FILENO) == 0 &&
                 posix_spawn_file_actions_adddup2(&actions, fd, STDERR_FILENO) == 0 &&
                 posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0) == 0;
#if defined(POSIX_SPAWN_CLOEXEC_DEFAULT)
    ready = ready && posix_spawnattr_setflags(&attributes, POSIX_SPAWN_CLOEXEC_DEFAULT) == 0;
#endif
    // The sampler needs no environment from the test.
    char* environment[] = {nullptr};
    pid_t child;
    const bool started = ready && posix_spawn(&child, argv[0], &actions, &attributes,
                                              const_cast<char* const*>(argv), environment) == 0;
    posix_spawnattr_destroy(&attributes);
    posix_spawn_file_actions_destroy(&actions);
    if (!started) return false;

    int status;
    pid_t result;
    do {
        result = waitpid(child, &status, 0);
    } while (result < 0 && errno == EINTR);

    std::rewind(output.get());
    char buffer[4096];
    while (const auto count = std::fread(buffer, 1, sizeof(buffer), output.get()))
        std::fwrite(buffer, 1, count, stderr);
    return result == child && WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

bool dump_thread_stacks() {
    const auto pid = std::to_string(getpid());
    const char* argv[] = {"/usr/bin/sample", pid.c_str(), "1", "-mayDie", "-file", "/dev/stdout", nullptr};
    return log_tool(argv);
}
#elif defined(__linux__)
// A child debugger cannot normally attach to its parent on Linux. Capture
// the frames on the thread and resolve their names outside the handler.
struct ThreadTrace {
    int tid;
    int count;
    void* frames[PIPE_BUF / sizeof(void*) - 1];
};
static_assert(sizeof(ThreadTrace) <= PIPE_BUF);

using Unwind = int (*)(void**, int);
std::atomic<Unwind> unwind_thread{nullptr};
std::atomic<int> trace_output{-1};
static_assert(std::atomic<Unwind>::is_always_lock_free && std::atomic<int>::is_always_lock_free);

void trace_here(int, siginfo_t* info, void*) {
    const int saved = errno;
    if (info->si_code == SI_TKILL && info->si_pid == getpid()) {
        ThreadTrace trace;
        trace.tid = int(syscall(SYS_gettid));
        trace.count = unwind_thread.load()(trace.frames, int(std::size(trace.frames)));
        // Each datagram has one stack. The interrupted thread never waits for the reader.
        const size_t size = offsetof(ThreadTrace, frames) + size_t(trace.count > 0 ? trace.count : 0) * sizeof(void*);
        const ssize_t written = send(trace_output.load(), &trace, size, MSG_DONTWAIT | MSG_NOSIGNAL);
        (void)written;
    }
    errno = saved;
}

// Start one reader on the first long case. A thread can exit or block
// SIGURG. Never wait for a particular thread or a particular trace count.
bool start_stack_reader() {
    struct sigaction previous{}, action{};
    if (sigaction(SIGURG, nullptr, &previous) != 0 || previous.sa_handler != SIG_DFL) return false;
    void* library = dlopen("libunwind.so.8", RTLD_NOW | RTLD_LOCAL);
    if (!library) return false;
    auto unwind = reinterpret_cast<Unwind>(dlsym(library, "unw_backtrace"));
    if (!unwind) return false;
    ThreadTrace trace;
    if (unwind(trace.frames, int(std::size(trace.frames))) <= 0) return false;
    int fds[2];
    if (socketpair(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0, fds) != 0) return false;
    action.sa_sigaction = trace_here;
    action.sa_flags = SA_RESTART | SA_SIGINFO;
    sigemptyset(&action.sa_mask);
    unwind_thread.store(unwind);
    trace_output.store(fds[1]);
    if (sigaction(SIGURG, &action, nullptr) == 0) {
        try {
            std::thread([fd = fds[0]] {
                ThreadTrace result;
                for (;;) {
                    const auto bytes = read(fd, &result, sizeof(result));
                    if (bytes < 0 && errno == EINTR) continue;
                    if (bytes < ssize_t(offsetof(ThreadTrace, frames))) break;
                    std::fprintf(stderr, "Thread %d\n", result.tid);
                    if (result.count > 0) backtrace_symbols_fd(result.frames, result.count, STDERR_FILENO);
                }
            }).detach();
            return true;
        } catch (const std::exception&) {
            sigaction(SIGURG, &previous, nullptr);
        }
    }
    close(fds[1]);
    close(fds[0]);
    return false;
}

bool dump_thread_stacks() {
    static const bool ready = start_stack_reader();
    if (!ready) return false;
    std::unique_ptr<DIR, int (*)(DIR*)> tasks(opendir("/proc/self/task"), closedir);
    if (!tasks) return false;
    while (auto* task = readdir(tasks.get())) {
        const int tid = std::atoi(task->d_name);
        if (tid > 0) syscall(SYS_tgkill, getpid(), tid, SIGURG);
    }
    return true;
}
#else
bool dump_thread_stacks() { return false; }
#endif

void report_thread_stacks(const std::string& name) noexcept {
#if defined(__APPLE__) || defined(__linux__)
    // A closed log pipe must not send SIGPIPE to the test. This thread exits after the report.
    sigset_t blocked;
    sigemptyset(&blocked);
    sigaddset(&blocked, SIGPIPE);
    pthread_sigmask(SIG_BLOCK, &blocked, nullptr);
#endif
    std::fprintf(stderr, "\nTest %s is still active.\n", name.c_str());
    try {
        if (dump_thread_stacks()) return;
    } catch (const std::exception&) {
        // Diagnostic failures do not affect the case.
    }
    std::fputs("Thread diagnostics are unavailable.\n", stderr);
}

} // namespace
} // namespace caliper_test
