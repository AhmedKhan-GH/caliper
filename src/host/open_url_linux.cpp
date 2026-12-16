#include <gio/gio.h>
#include <gio/gunixfdlist.h>
#include <glib/gstdio.h>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>

namespace caliper_host {
namespace {

struct ScopedFd {
    int fd;

    explicit ScopedFd(int fd = -1) : fd(fd) {}
    ~ScopedFd() { if (fd >= 0) close(fd); }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
};

bool same_file(const struct stat& first, const struct stat& second) {
    return first.st_dev == second.st_dev && first.st_ino == second.st_ino;
}

struct Redirect {
    ScopedFd directory;
    ScopedFd file;
    std::string name;

    explicit Redirect(const std::string& path)
        : directory(open(path.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)) {}

    bool matches(int directory_fd, const char* filename) const {
        struct stat owned, entry;
        return file.fd >= 0 && fstat(file.fd, &owned) == 0 &&
               fstatat(directory_fd, filename, &entry, AT_SYMLINK_NOFOLLOW) == 0 && same_file(owned, entry);
    }

    ~Redirect() {
        if (matches(directory.fd, name.c_str())) unlinkat(directory.fd, name.c_str(), 0);
    }
};

bool use_platform_dirs() {
    const char* setting = g_getenv("JUPYTER_PLATFORM_DIRS");
    if (!setting) return false;
    for (const char* off : {"no", "n", "false", "off", "0", "0.0"}) {
        if (g_ascii_strcasecmp(setting, off) == 0) return false;
    }
    return true;
}

std::string runtime_directory() {
    const char* runtime = g_getenv("JUPYTER_RUNTIME_DIR");
    if (runtime && *runtime) return runtime;
    const char* data = g_getenv("JUPYTER_DATA_DIR");
    if (data && *data) return std::string(data) + "/runtime";
    const char* xdg = g_getenv("XDG_DATA_HOME");
    if (xdg && *xdg && (*xdg == '/' || !use_platform_dirs())) return std::string(xdg) + "/jupyter/runtime";
    const char* home = g_getenv("HOME");
    if (!home) home = g_get_home_dir();
    return home ? std::string(home) + "/.local/share/jupyter/runtime" : std::string();
}

std::string redirect_html(const std::string& url) {
    const std::unique_ptr<char, decltype(&g_free)> link(g_markup_escape_text(url.c_str(), -1), g_free);
    // The refresh and the script follow Jupyter's browser-open.html. The
    // script reads the same target as the fallback link from the document.
    return std::string("<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
                       "<title>Open in Browser</title>\n<meta http-equiv=\"refresh\" content=\"1;url=") + link.get() +
           "\">\n</head>\n<body>\n<a id=\"viewer\" href=\"" + link.get() + "\">Open Viewer</a>\n"
           "<script>setTimeout(function () { window.location.href = document.getElementById('viewer').href; }, "
           "1000);</script>\n</body>\n</html>\n";
}

bool write_redirect(int fd, std::string_view html) {
    if (fchmod(fd, 0600) != 0) return false;
    while (!html.empty()) {
        const ssize_t count = write(fd, html.data(), html.size());
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) return false;
        html.remove_prefix(static_cast<size_t>(count));
    }
    return true;
}

bool portal_open_file(int fd) {
    // Keep the sender connected while the portal handles its request.
    static std::unique_ptr<GDBusConnection, decltype(&g_object_unref)> bus(nullptr, g_object_unref);
    if (!bus || g_dbus_connection_is_closed(bus.get())) {
        const std::unique_ptr<char, decltype(&g_free)> address(
            g_dbus_address_get_for_bus_sync(G_BUS_TYPE_SESSION, nullptr, nullptr), g_free);
        if (!address) return false;
        bus.reset(g_dbus_connection_new_for_address_sync(address.get(),
            GDBusConnectionFlags(G_DBUS_CONNECTION_FLAGS_AUTHENTICATION_CLIENT | G_DBUS_CONNECTION_FLAGS_MESSAGE_BUS_CONNECTION),
            nullptr, nullptr, nullptr));
        if (!bus) return false;
    }

    const std::unique_ptr<GUnixFDList, decltype(&g_object_unref)> files(g_unix_fd_list_new(), g_object_unref);
    const int index = g_unix_fd_list_append(files.get(), fd, nullptr);
    if (index < 0) return false;

    GVariant* options = g_variant_new_array(G_VARIANT_TYPE("{sv}"), nullptr, 0);
    const std::unique_ptr<GVariant, decltype(&g_variant_unref)> reply(
        g_dbus_connection_call_with_unix_fd_list_sync(
            bus.get(), "org.freedesktop.portal.Desktop", "/org/freedesktop/portal/desktop",
            "org.freedesktop.portal.OpenURI", "OpenFile", g_variant_new("(sh@a{sv})", "", index, options),
            G_VARIANT_TYPE("(o)"), G_DBUS_CALL_FLAGS_NONE, -1, files.get(), nullptr, nullptr, nullptr), g_variant_unref);
    return static_cast<bool>(reply);
}

}  // namespace

bool open_browser_redirect(const std::string& url, std::string* why) {
    // Keep the published inode until the next handoff or normal process exit.
    static std::mutex mutex;
    static std::unique_ptr<Redirect> current;
    const std::lock_guard<std::mutex> lock(mutex);
    const auto fail = [why](const char* reason) {
        if (why) *why = reason;
        return false;
    };

    std::string path = runtime_directory();
    while (path.size() > 1 && path.back() == '/') path.pop_back();
    if (path.empty() || g_mkdir_with_parents(path.c_str(), 0700) != 0)
        return fail("the browser runtime directory is unavailable");
    auto next = std::make_unique<Redirect>(path);
    const int dir = next->directory.fd;
    struct stat directory_info;
    if (dir < 0 || fstat(dir, &directory_info) != 0 || directory_info.st_uid != geteuid() ||
        (directory_info.st_mode & (S_IWGRP | S_IWOTH)) != 0)
        return fail("the browser runtime directory must permit writes only by its owner");

    const std::unique_ptr<char, decltype(&g_free)> uuid(g_uuid_string_random(), g_free);
    next->name = std::string(".browser-open-") + uuid.get();
    next->file.fd = openat(dir, next->name.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (next->file.fd < 0 || !write_redirect(next->file.fd, redirect_html(url)))
        return fail("the browser redirect file cannot be written");

    const ScopedFd read_only(openat(dir, next->name.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC));
    struct stat written, readable;
    if (read_only.fd < 0 || fstat(next->file.fd, &written) != 0 || fstat(read_only.fd, &readable) != 0 ||
        !same_file(written, readable))
        return fail("the browser redirect file cannot be read");

    std::string name = "nbserver-" + std::to_string(getpid()) + "-open.html";
    // Publish the complete file. Only replace the inode from our last open.
    const bool replace = current && current->matches(dir, name.c_str());
    if (renameat2(dir, next->name.c_str(), dir, name.c_str(), replace ? 0 : RENAME_NOREPLACE) != 0)
        return fail("the browser redirect file cannot be published");
    next->name.swap(name);
    current.reset();

    // The method reply contains the request handle. The browser can open
    // the redirect after this call returns.
    if (!portal_open_file(read_only.fd)) return fail("the desktop portal could not open the browser redirect");
    current = std::move(next);
    return true;
}

}  // namespace caliper_host
