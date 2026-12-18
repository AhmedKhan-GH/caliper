// Tests of the Linux system store (secret_service_store_linux.cpp) against a
// private Secret Service. GLib's GTestDBus gives a private D-Bus session bus
// without service files, thus nothing starts on demand and no prompt can
// appear. gnome-keyring-daemon runs on it with a private home, data folder and
// control folder, and --unlock creates its login keyring. The test starts and
// stops the daemon as libsecret's own tests start their mock service. The
// person's session bus and login keyring are never reached.
//
// libsecret keeps one bus connection for the process, thus one test case runs
// the whole sequence: first no Secret Service, then one.
#include <caliper_builder/agent/key_store.h>

#include <doctest/doctest.h>
#include <gio/gio.h>

#include <signal.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <vector>

using namespace caliper_builder;
using namespace caliper_builder::agent;

namespace {

const std::string kKey = "sk-ant-api03-TESTONLY-key-0123456789abcdefABCDEF_-";

using Variant = std::unique_ptr<GVariant, decltype(&g_variant_unref)>;
using Bus = std::unique_ptr<GDBusConnection, decltype(&g_object_unref)>;

// A new folder from a mkdtemp() template, removed with its contents.
class Folder {
public:
    explicit Folder(const std::string& pattern) {
        std::vector<char> name(pattern.begin(), pattern.end());
        name.push_back('\0');
        REQUIRE(mkdtemp(name.data()) != nullptr);
        path_ = name.data();
    }
    ~Folder() {
        std::error_code ignored;
        std::filesystem::remove_all(path_, ignored);
    }
    Folder(const Folder&) = delete;
    Folder& operator=(const Folder&) = delete;
    const std::string& path() const { return path_; }

private:
    std::string path_;
};

// The test folder of this module (CALIPER_BUILDER_TEST_TMP).
std::string test_folder() {
    std::filesystem::create_directories(CALIPER_BUILDER_TEST_TMP);
    return std::string(CALIPER_BUILDER_TEST_TMP) + "/keys-XXXXXX";
}

// The folder of the daemon's control socket. A socket path holds at most 107
// bytes (sun_path, unix(7)), thus it lives in the system's temporary folder.
std::string control_folder() {
    return (std::filesystem::temp_directory_path() / "caliper-keys-XXXXXX").string();
}

struct Descriptor {
    int fd = -1;
    ~Descriptor() {
        if (fd >= 0) close(fd);
    }
};

// The daemon, stopped and reaped at the end.
struct Daemon {
    GPid pid = 0;
    ~Daemon() {
        if (pid <= 0) return;
        kill(pid, SIGTERM);
        int status = 0;
        waitpid(pid, &status, 0);
    }
};

// The daemon stops when the test process ends, as in libsecret's mock service.
void stop_with_parent(gpointer) {
    prctl(PR_SET_PDEATHSIG, SIGTERM);
}

// Private folders and a private bus, and on request a private
// gnome-keyring-daemon. The bus stays until the process ends, when the watcher
// of GTestDBus stops it: libsecret holds the bus connection, and
// g_test_dbus_down() would wait for its release.
class PrivateSession {
public:
    PrivateSession() {
        for (const char* name : {"home", "data", "config", "cache"})
            REQUIRE(mkdir((root_.path() + "/" + name).c_str(), 0700) == 0);
        setenv("HOME", (root_.path() + "/home").c_str(), 1);
        setenv("XDG_DATA_HOME", (root_.path() + "/data").c_str(), 1);
        setenv("XDG_CONFIG_HOME", (root_.path() + "/config").c_str(), 1);
        setenv("XDG_CACHE_HOME", (root_.path() + "/cache").c_str(), 1);
        // libsecret's other backend and bus name, and the display of a prompt.
        unsetenv("SECRET_BACKEND");
        unsetenv("SECRET_SERVICE_BUS_NAME");
        unsetenv("WAYLAND_DISPLAY");
        // A write to a daemon that stopped then fails with EPIPE.
        signal(SIGPIPE, SIG_IGN);
        // Sets DBUS_SESSION_BUS_ADDRESS, and unsets DISPLAY and XDG_RUNTIME_DIR.
        g_test_dbus_up(g_test_dbus_new(G_TEST_DBUS_NONE));
    }

    PrivateSession(const PrivateSession&) = delete;
    PrivateSession& operator=(const PrivateSession&) = delete;

    // Starts gnome-keyring-daemon and returns when it is ready: with
    // --foreground it closes its standard output after it unlocks the login
    // keyring and owns org.freedesktop.secrets (daemon/gkd-main.c).
    void start_keyring() {
        const std::string control = "--control-directory=" + control_.path();
        const char* argv[] = {CALIPER_GNOME_KEYRING_DAEMON, "--foreground", "--unlock", "--components=secrets",
                              control.c_str(), nullptr};
        Descriptor input;
        Descriptor output;
        GError* error = nullptr;
        const gboolean spawned =
            g_spawn_async_with_pipes(nullptr, const_cast<char**>(argv), nullptr, G_SPAWN_DO_NOT_REAP_CHILD,
                                     stop_with_parent, nullptr, &daemon_.pid, &input.fd, &output.fd, nullptr, &error);
        REQUIRE_MESSAGE(spawned, (error ? error->message : ""));
        // --unlock reads the password of the login keyring to the end of the input.
        const std::string password = "caliper-test";
        REQUIRE(write(input.fd, password.data(), password.size()) == static_cast<ssize_t>(password.size()));
        close(input.fd);
        input.fd = -1;
        char buffer[256];
        ssize_t n = 0;
        while ((n = read(output.fd, buffer, sizeof buffer)) > 0 || (n < 0 && errno == EINTR)) {
        }
        int status = 0;
        const pid_t reaped = waitpid(daemon_.pid, &status, WNOHANG);
        if (reaped == daemon_.pid) daemon_.pid = 0;
        REQUIRE(reaped == 0);   // it still runs
    }

private:
    Folder root_{test_folder()};
    Folder control_{control_folder()};
    Daemon daemon_;
};

// The key that place_key_in_environment() gives the child, or the code of its error.
std::string placed(KeyStore& store, const std::string& provider) {
    acp::SpawnOptions spawn;
    const Error e = place_key_in_environment(store, provider, &spawn);
    if (e) return e.code;
    for (const auto& v : spawn.env)
        if (v.name == key_variable(provider)) return v.value;
    return "no key placed";
}

Bus session_bus() {
    Bus bus(g_bus_get_sync(G_BUS_TYPE_SESSION, nullptr, nullptr), g_object_unref);
    REQUIRE(bus);
    return bus;
}

Variant call(GDBusConnection* bus, const char* path, const char* interface, const char* method, GVariant* args,
             const char* reply) {
    GError* error = nullptr;
    Variant result(g_dbus_connection_call_sync(bus, "org.freedesktop.secrets", path, interface, method, args,
                                               G_VARIANT_TYPE(reply), G_DBUS_CALL_FLAGS_NONE, G_MAXINT, nullptr,
                                               &error),
                   g_variant_unref);
    REQUIRE_MESSAGE(result, (error ? error->message : ""));
    return result;
}

struct Found {
    std::vector<std::string> unlocked;
    std::vector<std::string> locked;
};

// The provider's items as the Secret Service API itself finds them
// (SearchItems), without libsecret.
Found search_items(const char* account) {
    const Bus bus = session_bus();
    GVariantBuilder query;
    g_variant_builder_init(&query, G_VARIANT_TYPE("a{ss}"));
    g_variant_builder_add(&query, "{ss}", "service", kKeychainService);
    g_variant_builder_add(&query, "{ss}", "account", account);
    const Variant reply = call(bus.get(), "/org/freedesktop/secrets", "org.freedesktop.Secret.Service",
                               "SearchItems", g_variant_new("(a{ss})", &query), "(aoao)");
    Found found;
    for (gsize list = 0; list < 2; ++list) {
        const Variant paths(g_variant_get_child_value(reply.get(), list), g_variant_unref);
        GVariantIter each;
        g_variant_iter_init(&each, paths.get());
        const char* path = nullptr;
        while (g_variant_iter_next(&each, "&o", &path)) (list == 0 ? found.unlocked : found.locked).push_back(path);
    }
    return found;
}

struct Item {
    std::string label;
    std::map<std::string, std::string> attributes;
};

// The label and the attributes of an item, from its D-Bus properties.
Item read_item(const std::string& path) {
    const Bus bus = session_bus();
    const Variant reply = call(bus.get(), path.c_str(), "org.freedesktop.DBus.Properties", "GetAll",
                               g_variant_new("(s)", "org.freedesktop.Secret.Item"), "(a{sv})");
    const Variant properties(g_variant_get_child_value(reply.get(), 0), g_variant_unref);
    Item item;
    const char* label = "";
    g_variant_lookup(properties.get(), "Label", "&s", &label);
    item.label = label;
    const Variant attributes(g_variant_lookup_value(properties.get(), "Attributes", G_VARIANT_TYPE("a{ss}")),
                             g_variant_unref);
    REQUIRE(attributes);
    GVariantIter pairs;
    g_variant_iter_init(&pairs, attributes.get());
    const char* name = nullptr;
    const char* value = nullptr;
    while (g_variant_iter_next(&pairs, "{&s&s}", &name, &value)) item.attributes[name] = value;
    return item;
}

// Locks the default collection through the Secret Service API. GNOME Keyring
// locks it in the reply and returns no prompt.
void lock_default_collection() {
    const Bus bus = session_bus();
    const Variant alias = call(bus.get(), "/org/freedesktop/secrets", "org.freedesktop.Secret.Service", "ReadAlias",
                               g_variant_new("(s)", "default"), "(o)");
    const char* collection = nullptr;
    g_variant_get(alias.get(), "(&o)", &collection);
    const char* const objects[] = {collection};
    const Variant reply = call(bus.get(), "/org/freedesktop/secrets", "org.freedesktop.Secret.Service", "Lock",
                               g_variant_new("(@ao)", g_variant_new_objv(objects, 1)), "(aoo)");
    const char* prompt = nullptr;
    g_variant_get_child(reply.get(), 1, "&o", &prompt);
    REQUIRE(std::string(prompt) == "/");
}

}  // namespace

TEST_CASE("the Linux store keeps a key per provider in the Secret Service, and reports when none answers") {
    PrivateSession session;
    std::unique_ptr<KeyStore> store = make_system_key_store();

    // No Secret Service on the bus: the store reports keystore.unsupported, as
    // on a system without a credential store.
    const KeyPresence none = store->has(kAnthropicProvider);
    CHECK(none.error.code == "keystore.unsupported");
    CHECK_FALSE(none.present);
    const Error refused = store->set(kAnthropicProvider, kKey);
    CHECK(refused.code == "keystore.unsupported");
    CHECK(refused.message.find(kKey) == std::string::npos);
    CHECK(store->remove(kAnthropicProvider).code == "keystore.unsupported");
    CHECK(placed(*store, kAnthropicProvider) == "keystore.unsupported");

    session.start_keyring();

    KeyPresence p = store->has(kAnthropicProvider);
    CHECK(p.error.ok());
    CHECK_FALSE(p.present);
    CHECK(placed(*store, kAnthropicProvider) == "keystore.not_found");

    REQUIRE(store->set(kAnthropicProvider, kKey).ok());
    p = store->has(kAnthropicProvider);
    CHECK(p.error.ok());
    CHECK(p.present);
    CHECK(placed(*store, kAnthropicProvider) == kKey);
    // The names of the Keychain item, and libsecret's schema attribute.
    Found found = search_items(kAnthropicProvider);
    REQUIRE(found.unlocked.size() == 1);
    CHECK(found.locked.empty());
    const Item item = read_item(found.unlocked[0]);
    CHECK(item.label == "Caliper agent key (anthropic)");
    CHECK(item.attributes == std::map<std::string, std::string>{{"service", "caliper.agent-keys"},
                                                                {"account", "anthropic"},
                                                                {"xdg:schema", "ai.caliperapp.caliper.AgentKey"}});

    // A new key replaces the item.
    REQUIRE(store->set(kAnthropicProvider, kKey + "2").ok());
    CHECK(search_items(kAnthropicProvider).unlocked.size() == 1);
    CHECK(placed(*store, kAnthropicProvider) == kKey + "2");

    // Each provider has an item of its own.
    REQUIRE(store->set("openai", kKey + "-openai").ok());
    CHECK(placed(*store, "openai") == kKey + "-openai");
    CHECK(placed(*store, kAnthropicProvider) == kKey + "2");

    CHECK(store->remove(kAnthropicProvider).ok());
    CHECK_FALSE(store->has(kAnthropicProvider).present);
    CHECK(search_items(kAnthropicProvider).unlocked.empty());
    CHECK(placed(*store, kAnthropicProvider) == "keystore.not_found");
    CHECK(store->has("openai").present);
    CHECK(store->remove(kAnthropicProvider).ok());   // removing an absent key succeeds

    // In a locked keyring, has() still finds the item and unlocks nothing.
    lock_default_collection();
    found = search_items("openai");
    CHECK(found.unlocked.empty());
    REQUIRE(found.locked.size() == 1);
    p = store->has("openai");
    CHECK(p.error.ok());
    CHECK(p.present);
    found = search_items("openai");
    CHECK(found.unlocked.empty());
    CHECK(found.locked.size() == 1);
}
