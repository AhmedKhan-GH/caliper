#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "host/folder_picker_linux.h"

#include <memory>
#include <optional>
#include <string>
#include <utility>

namespace {

constexpr char kPortal[] = "org.freedesktop.portal.Desktop";
constexpr char kPortalPath[] = "/org/freedesktop/portal/desktop";
constexpr char kFileManager[] = "org.freedesktop.FileManager1";
constexpr char kRequestPath[] = "/org/freedesktop/portal/desktop/request/test/chooser";
constexpr char kStart[] = "/tmp/caliper-\xff";

using Variant = std::unique_ptr<GVariant, decltype(&g_variant_unref)>;

struct Desktop {
    std::unique_ptr<GTestDBus, decltype(&g_object_unref)> bus{g_test_dbus_new(G_TEST_DBUS_NONE), g_object_unref};
    GMainContext* context = caliper_host::folder_picker_linux::event_context();
    std::unique_ptr<GDBusConnection, decltype(&g_object_unref)> service{nullptr, g_object_unref};
    guint32 response_code = 0;
    const char* uri = "file:///tmp/Caliper%20Project";
    const char* second_uri = nullptr;
    bool respond_before_handle = true;
    bool refuse = false;
    bool disappear = false;
    const char* open_error = nullptr;

    Desktop() {
        g_test_dbus_up(bus.get());
        g_main_context_push_thread_default(context);
    }

    ~Desktop() {
        service.reset();
        caliper_host::poll_folder_picker_events();
        g_main_context_pop_thread_default(context);
    }

    void export_method(const char* name, const char* path, const char* xml) {
        const std::unique_ptr<GDBusNodeInfo, decltype(&g_dbus_node_info_unref)> node(
            g_dbus_node_info_new_for_xml(xml, nullptr), g_dbus_node_info_unref);
        REQUIRE(node);
        static const GDBusInterfaceVTable vtable{on_call, nullptr, nullptr, {}};
        REQUIRE(g_dbus_connection_register_object(service.get(), path, node->interfaces[0],
                                                  &vtable, this, nullptr, nullptr) != 0);
        Variant reply(g_dbus_connection_call_sync(service.get(), "org.freedesktop.DBus", "/org/freedesktop/DBus",
            "org.freedesktop.DBus", "RequestName", g_variant_new("(su)", name, 0u),
            G_VARIANT_TYPE("(u)"), G_DBUS_CALL_FLAGS_NONE, G_MAXINT, nullptr, nullptr), g_variant_unref);
        REQUIRE(reply);
        guint32 status = 0;
        g_variant_get(reply.get(), "(u)", &status);
        REQUIRE(status == 1);
    }

    static void on_call(GDBusConnection* connection, const char* sender, const char*, const char*,
                        const char* method, GVariant* args, GDBusMethodInvocation* call, gpointer data) {
        auto& desktop = *static_cast<Desktop*>(data);
        if (std::string(method) == "ShowItems") {
            GVariantIter* uris;
            const char* startup_id;
            g_variant_get(args, "(as&s)", &uris, &startup_id);
            const char* item = "";
            CHECK(g_variant_iter_n_children(uris) == 1);
            CHECK(g_variant_iter_next(uris, "&s", &item));
            CHECK(std::string(item) == "file:///tmp/Caliper%20Project");
            CHECK(std::string(startup_id).empty());
            g_variant_iter_free(uris);
            if (desktop.refuse) g_dbus_method_invocation_return_dbus_error(call, "org.test.Refused", "Refused");
            else g_dbus_method_invocation_return_value(call, g_variant_new("()"));
            return;
        }

        const char* parent;
        const char* title;
        GVariant* options;
        g_variant_get(args, "(&s&s@a{sv})", &parent, &title, &options);
        CHECK(std::string(parent) == "x11:2a");
        CHECK(std::string(title) == "Open Project");
        const char* label = "";
        CHECK(g_variant_lookup(options, "accept_label", "&s", &label));
        CHECK(std::string(label) == "Open");
        const char* token = "";
        CHECK(g_variant_lookup(options, "handle_token", "&s", &token));
        CHECK(g_str_has_prefix(token, "caliper_"));
        gboolean directory = false;
        gboolean multiple = true;
        CHECK(g_variant_lookup(options, "directory", "b", &directory));
        CHECK(g_variant_lookup(options, "multiple", "b", &multiple));
        CHECK(directory);
        CHECK_FALSE(multiple);
        Variant start(g_variant_lookup_value(options, "current_folder", G_VARIANT_TYPE_BYTESTRING), g_variant_unref);
        CHECK(start);
        if (start) {
            gsize size = 0;
            const char* bytes = static_cast<const char*>(g_variant_get_fixed_array(start.get(), &size, 1));
            CHECK(std::string(bytes, size) == std::string(kStart, sizeof(kStart)));
        }
        g_variant_unref(options);

        if (desktop.open_error) {
            g_dbus_method_invocation_return_dbus_error(call, desktop.open_error, "OpenFile failed");
            return;
        }
        const std::string destination(sender);
        const bool early_response = desktop.respond_before_handle && !desktop.disappear;
        if (!early_response) g_dbus_method_invocation_return_value(call, g_variant_new("(o)", kRequestPath));
        if (!desktop.disappear) {
            GVariantBuilder results;
            g_variant_builder_init(&results, G_VARIANT_TYPE_VARDICT);
            const char* uris[] = {desktop.uri, desktop.second_uri, nullptr};
            g_variant_builder_add(&results, "{sv}", "uris", g_variant_new_strv(uris, -1));
            // Use a request path that differs from the path for the token.
            CHECK(g_dbus_connection_emit_signal(connection, destination.c_str(), "/org/freedesktop/portal/desktop/request/test/other",
                "org.freedesktop.portal.Request", "Response", g_variant_new("(u@a{sv})", 1u,
                g_variant_new_array(G_VARIANT_TYPE("{sv}"), nullptr, 0)), nullptr));
            CHECK(g_dbus_connection_emit_signal(connection, destination.c_str(), kRequestPath,
                "org.freedesktop.portal.Request", "Response",
                g_variant_new("(ua{sv})", desktop.response_code, &results), nullptr));
            if (early_response) g_dbus_method_invocation_return_value(call, g_variant_new("(o)", kRequestPath));
        } else {
            g_dbus_connection_call(connection, "org.freedesktop.DBus", "/org/freedesktop/DBus", "org.freedesktop.DBus",
                "ReleaseName", g_variant_new("(s)", kPortal), G_VARIANT_TYPE("(u)"),
                G_DBUS_CALL_FLAGS_NONE, G_MAXINT, nullptr, nullptr, nullptr);
        }
    }
};

void check_choice(GMainContext* context, std::optional<std::string> expected) {
    const auto answered = std::make_shared<bool>(false);
    const auto finish = [answered, expected = std::move(expected)](std::optional<std::string> folder) {
        CHECK_FALSE(std::exchange(*answered, true));
        CHECK(folder.has_value() == expected.has_value());
        if (folder && expected) CHECK(*folder == *expected);
    };
    caliper_host::folder_picker_linux::choose("x11:2a", {"Open", kStart, true, [finish] { finish(std::nullopt); }},
        [finish](const std::string& path) { finish(path); });
    CHECK_FALSE(*answered);
    while (!*answered) g_main_context_iteration(context, true);
}

}  // namespace

TEST_CASE("Linux Folder Chooser and File Manager Use the Desktop Bus") {
    Desktop desktop;
    desktop.service.reset(g_dbus_connection_new_for_address_sync(g_test_dbus_get_bus_address(desktop.bus.get()),
        GDBusConnectionFlags(G_DBUS_CONNECTION_FLAGS_AUTHENTICATION_CLIENT | G_DBUS_CONNECTION_FLAGS_MESSAGE_BUS_CONNECTION),
        nullptr, nullptr, nullptr));
    REQUIRE(desktop.service);
    check_choice(desktop.context, std::nullopt);
    desktop.export_method(kPortal, kPortalPath, R"(<node><interface name="org.freedesktop.portal.FileChooser">
        <method name="OpenFile"><arg type="s" direction="in"/><arg type="s" direction="in"/>
        <arg type="a{sv}" direction="in"/><arg type="o" direction="out"/></method></interface></node>)");
    desktop.export_method(kFileManager, "/org/freedesktop/FileManager1", R"(<node><interface name="org.freedesktop.FileManager1">
        <method name="ShowItems"><arg type="as" direction="in"/><arg type="s" direction="in"/></method></interface></node>)");

    const auto hidden = caliper_host::native_folder_chooser(nullptr, true);
    REQUIRE(hidden);
    hidden({"Open", kStart, true, [] { FAIL_CHECK("The hidden chooser signaled unavailable"); }},
        [](const std::string&) { FAIL_CHECK("The hidden chooser answered"); });

    check_choice(desktop.context, "/tmp/Caliper Project");
    desktop.respond_before_handle = false;
    check_choice(desktop.context, "/tmp/Caliper Project");
    desktop.respond_before_handle = true;
    desktop.uri = "file://localhost/tmp/Caliper%20Project";
    check_choice(desktop.context, "/tmp/Caliper Project");
    desktop.response_code = 1;
    check_choice(desktop.context, "");
    desktop.response_code = 2;
    check_choice(desktop.context, "");
    desktop.response_code = 0;
    desktop.second_uri = "file:///tmp/Other";
    check_choice(desktop.context, "");
    desktop.second_uri = nullptr;
    desktop.uri = "file://remote.example/tmp/Caliper%20Project";
    check_choice(desktop.context, "");
    desktop.uri = "smb://remote.example/projects";
    check_choice(desktop.context, "");

    desktop.open_error = "org.freedesktop.DBus.Error.UnknownMethod";
    check_choice(desktop.context, std::nullopt);
    desktop.open_error = "org.freedesktop.DBus.Error.UnknownInterface";
    check_choice(desktop.context, std::nullopt);
    desktop.open_error = "org.freedesktop.portal.Error.NotAllowed";
    check_choice(desktop.context, "");
    desktop.open_error = "org.freedesktop.DBus.Error.AccessDenied";
    check_choice(desktop.context, "");
    desktop.open_error = nullptr;

    const auto reveal = [&] {
        std::optional<bool> shown;
        caliper_host::reveal_in_file_manager("/tmp/Caliper Project", [&](bool ok) { shown = ok; });
        CHECK_FALSE(shown.has_value());
        while (!shown) g_main_context_iteration(desktop.context, true);
        return *shown;
    };
    CHECK(reveal());
    desktop.refuse = true;
    CHECK_FALSE(reveal());
    desktop.disappear = true;
    check_choice(desktop.context, "");

    // The daemon stops asynchronously. Wait for the service to lose its bus.
    g_test_dbus_stop(desktop.bus.get());
    while (!g_dbus_connection_is_closed(desktop.service.get()))
        g_main_context_iteration(desktop.context, true);
    check_choice(desktop.context, std::nullopt);
}
