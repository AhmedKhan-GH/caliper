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
        gchar* root = g_dir_make_tmp("caliper-keys-XXXXXX", nullptr);
        REQUIRE(root != nullptr);
        root_ = root;
        g_free(root);
        for (const char* name : {"home", "data", "config", "cache", "control"})
            REQUIRE(mkdir((root_ + "/" + name).c_str(), 0700) == 0);
        setenv("HOME", (root_ + "/home").c_str(), 1);
        setenv("XDG_DATA_HOME", (root_ + "/data").c_str(), 1);
        setenv("XDG_CONFIG_HOME", (root_ + "/config").c_str(), 1);
        setenv("XDG_CACHE_HOME", (root_ + "/cache").c_str(), 1);
        // libsecret's other backend and bus name, and the display of a prompt.
        unsetenv("SECRET_BACKEND");
        unsetenv("SECRET_SERVICE_BUS_NAME");
        unsetenv("WAYLAND_DISPLAY");
        // Sets DBUS_SESSION_BUS_ADDRESS, and unsets DISPLAY and XDG_RUNTIME_DIR.
        g_test_dbus_up(g_test_dbus_new(G_TEST_DBUS_NONE));
    }

    ~PrivateSession() {
        if (daemon_ > 0) {
            kill(daemon_, SIGTERM);
            int status = 0;
            waitpid(daemon_, &status, 0);
        }
        std::error_code ignored;
        std::filesystem::remove_all(root_, ignored);
    }

    PrivateSession(const PrivateSession&) = delete;
    PrivateSession& operator=(const PrivateSession&) = delete;

    // Starts gnome-keyring-daemon and returns when it is ready: with
    // --foreground it closes its standard output after it unlocks the login
    // keyring and owns org.freedesktop.secrets (daemon/gkd-main.c).
    void start_keyring() {
        const std::string control = "--control-directory=" + root_ + "/control";
        const char* argv[] = {CALIPER_GNOME_KEYRING_DAEMON, "--foreground", "--unlock", "--components=secrets",
                              control.c_str(), nullptr};
        int input = -1;
        int output = -1;
        GError* error = nullptr;
        const gboolean spawned =
            g_spawn_async_with_pipes(nullptr, const_cast<char**>(argv), nullptr, G_SPAWN_DO_NOT_REAP_CHILD,
                                     stop_with_parent, nullptr, &daemon_, &input, &output, nullptr, &error);
        REQUIRE_MESSAGE(spawned, (error ? error->message : ""));
        // --unlock reads the password of the login keyring to the end of the input.
        const std::string password = "caliper-test";
        REQUIRE(write(input, password.data(), password.size()) == static_cast<ssize_t>(password.size()));
        close(input);
        char buffer[256];
        ssize_t n = 0;
        while ((n = read(output, buffer, sizeof buffer)) > 0 || (n < 0 && errno == EINTR)) {
        }
        close(output);
        int status = 0;
        REQUIRE(waitpid(daemon_, &status, WNOHANG) == 0);   // it still runs
    }

private:
    std::string root_;
    GPid daemon_ = 0;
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

struct Item {
    std::string label;
    std::map<std::string, std::string> attributes;
};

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

// The provider's items as the Secret Service API itself gives them
// (SearchItems, then the item's properties), without libsecret.
std::vector<Item> items_of(const char* account) {
    std::unique_ptr<GDBusConnection, decltype(&g_object_unref)> bus(
        g_bus_get_sync(G_BUS_TYPE_SESSION, nullptr, nullptr), g_object_unref);
    REQUIRE(bus);
    GVariantBuilder query;
    g_variant_builder_init(&query, G_VARIANT_TYPE("a{ss}"));
    g_variant_builder_add(&query, "{ss}", "service", kKeychainService);
    g_variant_builder_add(&query, "{ss}", "account", account);
    const Variant found = call(bus.get(), "/org/freedesktop/secrets", "org.freedesktop.Secret.Service",
                               "SearchItems", g_variant_new("(a{ss})", &query), "(aoao)");
    std::vector<Item> items;
    for (gsize list = 0; list < 2; ++list) {   // the unlocked, then the locked items
        const Variant paths(g_variant_get_child_value(found.get(), list), g_variant_unref);
        GVariantIter each;
        g_variant_iter_init(&each, paths.get());
        const char* path = nullptr;
        while (g_variant_iter_next(&each, "&o", &path)) {
            const Variant reply = call(bus.get(), path, "org.freedesktop.DBus.Properties", "GetAll",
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
            items.push_back(std::move(item));
        }
    }
    return items;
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
    std::vector<Item> items = items_of(kAnthropicProvider);
    REQUIRE(items.size() == 1);
    CHECK(items[0].label == "Caliper agent key (anthropic)");
    CHECK(items[0].attributes == std::map<std::string, std::string>{{"service", "caliper.agent-keys"},
                                                                    {"account", "anthropic"},
                                                                    {"xdg:schema", "ai.caliperapp.caliper.AgentKey"}});

    // A new key replaces the item.
    REQUIRE(store->set(kAnthropicProvider, kKey + "2").ok());
    CHECK(items_of(kAnthropicProvider).size() == 1);
    CHECK(placed(*store, kAnthropicProvider) == kKey + "2");

    // Each provider has an item of its own.
    REQUIRE(store->set("openai", kKey + "-openai").ok());
    CHECK(placed(*store, "openai") == kKey + "-openai");
    CHECK(placed(*store, kAnthropicProvider) == kKey + "2");

    CHECK(store->remove(kAnthropicProvider).ok());
    CHECK_FALSE(store->has(kAnthropicProvider).present);
    CHECK(items_of(kAnthropicProvider).empty());
    CHECK(placed(*store, kAnthropicProvider) == "keystore.not_found");
    CHECK(store->has("openai").present);
    CHECK(store->remove(kAnthropicProvider).ok());   // removing an absent key succeeds
    CHECK(store->remove("openai").ok());
    CHECK_FALSE(store->has("openai").present);
}
