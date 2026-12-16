// Opening a link of the browser viewer in the default browser (open_url.h).
#include "open_url.h"

#include "../caliper_versions.gen.h"
#include "names_gen.h"

#include <cctype>
#include <cstring>
#include <string>
#include <thread>

#ifdef __APPLE__
#include <CoreFoundation/CoreFoundation.h>
#include <CoreServices/CoreServices.h>
#endif
#ifndef _WIN32
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#endif

namespace caliper_host {

#ifdef CALIPER_HAVE_LINUX_OPEN_URL
bool open_browser_redirect(const std::string& url, std::string* why);
#endif

bool viewer_link_openable(const std::string& url) {
    static const char kStart[] = "http://127.0.0.1:";
    if (url.size() > 1024 || url.compare(0, sizeof kStart - 1, kStart) != 0) return false;
    size_t i = sizeof kStart - 1;
    const size_t digits = i;
    while (i < url.size() && std::isdigit((unsigned char)url[i])) ++i;
    if (i == digits || i - digits > 5) return false;
    static const char kPage[] = "/" CALIPER_VERSION_HTTP_API_PREFIX "/blueprint?";
    if (url.compare(i, sizeof kPage - 1, kPage) != 0) return false;
    // The query: the token, then at most one instrument, and nothing else.
    std::string query = url.substr(i + sizeof kPage - 1), token, instrument;
    bool has_instrument = false;
    while (!query.empty()) {
        const size_t amp = query.find('&');
        const std::string part = query.substr(0, amp);
        query = amp == std::string::npos ? std::string() : query.substr(amp + 1);
        if (part.rfind("token=", 0) == 0 && token.empty()) {
            token = part.substr(6);
            if (token.empty()) return false;
            for (const char c : token)
                if (!std::isalnum((unsigned char)c) && c != '_' && c != '-') return false;
        } else if (part.rfind("instrument=", 0) == 0 && !has_instrument) {
            has_instrument = true;
            instrument = part.substr(11);
        } else {
            return false;
        }
        if (amp == std::string::npos) break;
    }
    return !token.empty() && (!has_instrument || viewer_instrument_id(instrument));
}

bool viewer_instrument_id(const std::string& id) {
    // The workspace's rule for an instrument id, the blueprint format's: a lower-case
    // letter, then at most 63 lower-case letters, digits, _ or -.
    if (id.empty() || id.size() > 64 || id[0] < 'a' || id[0] > 'z') return false;
    for (const char c : id)
        if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-')) return false;
    return true;
}

#ifndef _WIN32
bool spawn_detached(const std::vector<std::string>& args, std::string* why) {
    if (args.empty()) {
        if (why) *why = "nothing to start";
        return false;
    }
    std::vector<std::string> copy = args;
    std::vector<char*> argv;
    for (auto& a : copy) argv.push_back(a.data());
    argv.push_back(nullptr);
    // Only the standard descriptors reach the child, each on /dev/null, so
    // that no descriptor of the app (a listening socket, a pipe) passes to
    // it or to a browser it starts, and nothing it prints lands in the app's
    // output; the signal mask and dispositions are the defaults, and it
    // leads a process group of its own.
    posix_spawn_file_actions_t actions;
    posix_spawnattr_t attr;
    posix_spawn_file_actions_init(&actions);
    posix_spawnattr_init(&attr);
    posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
    posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, "/dev/null", O_WRONLY, 0);
    posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
    short flags = POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETSIGDEF | POSIX_SPAWN_SETPGROUP;
#if defined(POSIX_SPAWN_CLOEXEC_DEFAULT)
    flags |= POSIX_SPAWN_CLOEXEC_DEFAULT;   // every descriptor not acted on above is closed
#elif defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 34))
    posix_spawn_file_actions_addclosefrom_np(&actions, 3);
#endif
    posix_spawnattr_setflags(&attr, flags);
    posix_spawnattr_setpgroup(&attr, 0);
    sigset_t empty_set;
    sigemptyset(&empty_set);
    posix_spawnattr_setsigmask(&attr, &empty_set);
    sigset_t defaults;
    sigemptyset(&defaults);
    for (int sig : {SIGPIPE, SIGINT, SIGTERM, SIGHUP, SIGQUIT, SIGCHLD}) sigaddset(&defaults, sig);
    posix_spawnattr_setsigdefault(&attr, &defaults);
    pid_t pid = 0;
#ifdef __APPLE__
    const int rc = posix_spawn(&pid, argv[0], &actions, &attr, argv.data(), environ);
#else
    const int rc = posix_spawnp(&pid, argv[0], &actions, &attr, argv.data(), environ);
#endif
    posix_spawn_file_actions_destroy(&actions);
    posix_spawnattr_destroy(&attr);
    if (rc != 0) {
        if (why) *why = std::string("cannot start ") + args[0] + ": " + std::strerror(rc);
        return false;
    }
    // It hands its work over and exits; it is reaped off the calling thread.
    std::thread([pid] {
        int status = 0;
        waitpid(pid, &status, 0);
    }).detach();
    return true;
}
#endif

namespace {

// The viewer link carries a single-use launch code. Use platform APIs to
// keep the link off command lines.
bool open_with_platform(const std::string& url, std::string* why) {
#ifdef __APPLE__
    CFURLRef ref = CFURLCreateWithBytes(kCFAllocatorDefault, reinterpret_cast<const UInt8*>(url.data()),
                                        static_cast<CFIndex>(url.size()), kCFStringEncodingUTF8, nullptr);
    if (!ref) {
        if (why) *why = "the link is not a URL";
        return false;
    }
    const OSStatus status = LSOpenCFURLRef(ref, nullptr);
    CFRelease(ref);
    if (status != noErr) {
        if (why) *why = "the browser did not open the link (Launch Services error " + std::to_string((int)status) + ")";
        return false;
    }
    return true;
#elif defined(CALIPER_HAVE_LINUX_OPEN_URL)
    return open_browser_redirect(url, why);
#elif defined(__linux__)
    (void)url;
    if (why) *why = "This Linux build has no browser handoff support";
    return false;
#else
    (void)url;
    if (why)
        *why = "Open in browser runs on macOS only: here the link would reach the browser on a command line, which "
               "other programs can read";
    return false;
#endif
}

UrlOpener g_opener = nullptr;   // set_url_opener(): a test's

}  // namespace

void set_url_opener(UrlOpener opener) { g_opener = opener; }

bool open_in_default_browser(const std::string& url, std::string* why) {
    if (!viewer_link_openable(url)) {
        if (why) *why = std::string("not a link of ") + std::string(caliper_names::kProductWebTitle);
        return false;
    }
    return g_opener ? g_opener(url, why) : open_with_platform(url, why);
}

}  // namespace caliper_host
