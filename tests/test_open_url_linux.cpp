#define DOCTEST_CONFIG_IMPLEMENT
#include <doctest/doctest.h>

#include "caliper_versions.gen.h"
#include "host/open_url.h"

#include <gio/gio.h>
#include <gio/gunixfdlist.h>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <thread>

namespace {

namespace fs = std::filesystem;
constexpr char kPortal[] = "org.freedesktop.portal.Desktop";
constexpr char kPath[] = "/org/freedesktop/portal/desktop";
constexpr char kInterface[] = "org.freedesktop.portal.OpenURI";
constexpr char kHandle[] = "/org/freedesktop/portal/desktop/request/test/browser";
constexpr char kLink[] = "http://127.0.0.1:1/" CALIPER_VERSION_HTTP_API_PREFIX "/blueprint?token=";

template <typename T>
using Object = std::unique_ptr<T, decltype(&g_object_unref)>;

// This destructor runs after the redirect's process-exit cleanup.
struct TestFiles {
    fs::path root;
    fs::path clean_on_exit;

    ~TestFiles() {
        if (root.empty()) return;
        std::error_code check_error, cleanup_error;
        const bool clean = clean_on_exit.empty() || fs::is_empty(clean_on_exit, check_error);
        fs::remove_all(root, cleanup_error);
        if (!clean || cleanup_error) {
            std::fputs("Browser redirect test cleanup failed\n", stderr);
            std::_Exit(EXIT_FAILURE);
        }
    }
} files;

std::string source = "runtime";

fs::path configure_runtime() {
    const std::unique_ptr<char, decltype(&g_free)> root(g_dir_make_tmp("caliper-browser-test-XXXXXX", nullptr), g_free);
    REQUIRE(root);
    files.root = root.get();
    const fs::path home = files.root / "home";
    const fs::path xdg = files.root / "xdg";
    const fs::path data = files.root / "data";
    const fs::path runtime = files.root / "runtime with spaces";
    REQUIRE(g_setenv("HOME", home.c_str(), true));
    REQUIRE(g_setenv("JUPYTER_PLATFORM_DIRS", "false", true));
    REQUIRE(g_setenv("XDG_DATA_HOME", source == "home" ? "" : xdg.c_str(), true));
    REQUIRE(g_setenv("JUPYTER_DATA_DIR", source == "runtime" || source == "data" ? data.c_str() : "", true));
    REQUIRE(g_setenv("JUPYTER_RUNTIME_DIR", source == "runtime" ? (runtime.string() + "/").c_str() : "", true));

    if (source == "runtime") return runtime;
    if (source == "data") return data / "runtime";
    if (source == "xdg") return xdg / "jupyter/runtime";
    return home / ".local/share/jupyter/runtime";
}

struct Portal {
    Object<GTestDBus> bus{g_test_dbus_new(G_TEST_DBUS_NONE), g_object_unref};
    std::unique_ptr<GMainContext, decltype(&g_main_context_unref)> context{g_main_context_new(), g_main_context_unref};
    Object<GDBusConnection> service{nullptr, g_object_unref};
    Object<GDBusMessage> request{nullptr, g_object_unref};
    unsigned calls = 0;
    bool refuse = false;

    Portal() {
        g_unsetenv("G_DBUS_MONITOR");
        g_unsetenv("G_TEST_DBUS_DAEMON");
        g_test_dbus_up(bus.get());
        g_main_context_push_thread_default(context.get());
    }

    ~Portal() {
        service.reset();
        g_main_context_pop_thread_default(context.get());
    }

    void start() {
        service.reset(g_dbus_connection_new_for_address_sync(g_test_dbus_get_bus_address(bus.get()),
            GDBusConnectionFlags(G_DBUS_CONNECTION_FLAGS_AUTHENTICATION_CLIENT | G_DBUS_CONNECTION_FLAGS_MESSAGE_BUS_CONNECTION),
            nullptr, nullptr, nullptr));
        REQUIRE(service);
        const std::unique_ptr<GDBusNodeInfo, decltype(&g_dbus_node_info_unref)> node(
            g_dbus_node_info_new_for_xml(R"(<node><interface name="org.freedesktop.portal.OpenURI">
            <method name="OpenFile"><arg type="s" direction="in"/><arg type="h" direction="in"/>
            <arg type="a{sv}" direction="in"/><arg type="o" direction="out"/></method></interface></node>)", nullptr),
            g_dbus_node_info_unref);
        REQUIRE(node);
        static const GDBusInterfaceVTable vtable{on_call, nullptr, nullptr, {}};
        REQUIRE(g_dbus_connection_register_object(service.get(), kPath, node->interfaces[0], &vtable,
                                                  this, nullptr, nullptr) != 0);
        const std::unique_ptr<GVariant, decltype(&g_variant_unref)> reply(g_dbus_connection_call_sync(
            service.get(), "org.freedesktop.DBus", "/org/freedesktop/DBus", "org.freedesktop.DBus", "RequestName",
            g_variant_new("(su)", kPortal, 0u), G_VARIANT_TYPE("(u)"), G_DBUS_CALL_FLAGS_NONE, -1, nullptr, nullptr),
            g_variant_unref);
        REQUIRE(reply);
        guint32 status = 0;
        g_variant_get(reply.get(), "(u)", &status);
        REQUIRE(status == 1);
    }

    static void on_call(GDBusConnection*, const char*, const char*, const char*, const char*, GVariant*,
                        GDBusMethodInvocation* call, gpointer data) {
        auto& portal = *static_cast<Portal*>(data);
        ++portal.calls;
        portal.request.reset(G_DBUS_MESSAGE(g_object_ref(g_dbus_method_invocation_get_message(call))));
        if (portal.refuse)
            g_dbus_method_invocation_return_dbus_error(call, "org.test.Refused", "Private service error");
        else
            g_dbus_method_invocation_return_value(call, g_variant_new("(o)", kHandle));
    }

    bool open(const std::string& url, std::string* why = nullptr) {
        std::packaged_task<bool()> call([&] { return caliper_host::open_in_default_browser(url, why); });
        auto result = call.get_future();
        std::atomic<bool> done{false};
        std::thread client([&] {
            call();
            done = true;
            g_main_context_wakeup(context.get());
        });
        while (!done) g_main_context_iteration(context.get(), true);
        client.join();
        return result.get();
    }

    void check_file(const fs::path& path, const std::string& escaped_url, mode_t directory_mode = 0700) {
        REQUIRE(request);
        CHECK(g_strcmp0(g_dbus_message_get_path(request.get()), kPath) == 0);
        CHECK(g_strcmp0(g_dbus_message_get_interface(request.get()), kInterface) == 0);
        CHECK(g_strcmp0(g_dbus_message_get_member(request.get()), "OpenFile") == 0);
        GVariant* body = g_dbus_message_get_body(request.get());
        REQUIRE(g_variant_is_of_type(body, G_VARIANT_TYPE("(sha{sv})")));
        const char* parent;
        gint32 index;
        GVariant* options;
        g_variant_get(body, "(&sh@a{sv})", &parent, &index, &options);
        CHECK(std::string(parent).empty());
        CHECK(g_variant_n_children(options) == 0);
        g_variant_unref(options);

        GUnixFDList* list = g_dbus_message_get_unix_fd_list(request.get());
        REQUIRE(list);
        REQUIRE(g_unix_fd_list_get_length(list) == 1);
        REQUIRE(index == 0);
        const int fd = g_unix_fd_list_peek_fds(list, nullptr)[index];
        CHECK((fcntl(fd, F_GETFL) & O_ACCMODE) == O_RDONLY);
        struct stat received, named, dir;
        REQUIRE(fstat(fd, &received) == 0);
        REQUIRE(lstat(path.c_str(), &named) == 0);
        REQUIRE(stat(path.parent_path().c_str(), &dir) == 0);
        CHECK(received.st_dev == named.st_dev);
        CHECK(received.st_ino == named.st_ino);
        CHECK(S_ISREG(received.st_mode));
        CHECK((received.st_mode & 0777) == 0600);
        CHECK((dir.st_mode & 0777) == directory_mode);
        CHECK(received.st_uid == geteuid());
        CHECK(dir.st_uid == geteuid());
        REQUIRE(received.st_size > 0);
        std::string html(static_cast<size_t>(received.st_size), '\0');
        REQUIRE(pread(fd, html.data(), html.size(), 0) == received.st_size);
        CHECK(html.find("content=\"1;url=" + escaped_url + "\"") != std::string::npos);
        CHECK(html.find("href=\"" + escaped_url + "\"") != std::string::npos);
    }
};

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2) source = argv[1];
    return doctest::Context().run();
}

TEST_CASE("Linux Browser Redirect Uses the Desktop Portal") {
    const fs::path runtime = configure_runtime();
    const fs::path redirect = runtime / ("nbserver-" + std::to_string(getpid()) + "-open.html");
    const std::string first = std::string(kLink) + "fixture_one";
    const std::string second = std::string(kLink) + "fixture_two";
    Portal portal;
    // GTestDBus clears XDG_RUNTIME_DIR when it starts.
    REQUIRE(g_setenv("XDG_RUNTIME_DIR", (files.root / "unused").c_str(), true));
    portal.start();

    CHECK_FALSE(portal.open("file:///fixture"));
    CHECK_FALSE(fs::exists(runtime));
    CHECK(portal.calls == 0);

    REQUIRE(portal.open(first + "&instrument=demo"));
    portal.check_file(redirect, first + "&amp;instrument=demo");
    const std::string sender = g_dbus_message_get_sender(portal.request.get());
    REQUIRE(portal.open(second));
    portal.check_file(redirect, second);
    CHECK(sender == g_dbus_message_get_sender(portal.request.get()));
    CHECK(portal.calls == 2);

    portal.refuse = true;
    std::string why;
    CHECK_FALSE(portal.open(first, &why));
    CHECK(why == "the desktop portal could not open the browser redirect");
    CHECK(fs::is_empty(runtime));
    CHECK(portal.calls == 3);
    portal.refuse = false;

    REQUIRE(chmod(runtime.c_str(), 0775) == 0);
    CHECK_FALSE(portal.open(first));
    CHECK(fs::is_empty(runtime));
    REQUIRE(chmod(runtime.c_str(), 0700) == 0);

    const fs::path unrelated = files.root / "unrelated";
    REQUIRE((std::ofstream(unrelated) << "unchanged").good());
    fs::create_symlink(unrelated, redirect);
    CHECK_FALSE(portal.open(first));
    CHECK(fs::read_symlink(redirect) == unrelated);
    CHECK(std::ifstream(unrelated).get() == 'u');
    fs::remove(redirect);
    CHECK(portal.calls == 3);

    REQUIRE(portal.open(first));
    fs::remove(redirect);
    REQUIRE((std::ofstream(redirect) << "replacement").good());
    CHECK_FALSE(portal.open(second));
    CHECK(std::ifstream(redirect).get() == 'r');
    CHECK(portal.calls == 4);
    fs::remove(redirect);

    REQUIRE(chmod(runtime.c_str(), 0755) == 0);
    REQUIRE(portal.open(second));
    portal.check_file(redirect, second, 0755);
    files.clean_on_exit = runtime;
}
