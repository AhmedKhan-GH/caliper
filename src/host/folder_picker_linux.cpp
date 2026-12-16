#include "host/folder_picker_linux.h"

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#ifdef CALIPER_GLFW_X11
#define GLFW_EXPOSE_NATIVE_X11
#include <GLFW/glfw3native.h>
#endif

#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <utility>

namespace caliper_host {

GMainContext* folder_picker_linux::event_context() {
    static const std::unique_ptr<GMainContext, decltype(&g_main_context_unref)> context(
        g_main_context_new(), g_main_context_unref);
    return context.get();
}

namespace {

constexpr char kPortal[] = "org.freedesktop.portal.Desktop";
constexpr char kPortalPath[] = "/org/freedesktop/portal/desktop";
constexpr char kRequest[] = "org.freedesktop.portal.Request";
constexpr char kFileManager[] = "org.freedesktop.FileManager1";
using Bus = std::unique_ptr<GDBusConnection, decltype(&g_object_unref)>;
using Variant = std::unique_ptr<GVariant, decltype(&g_variant_unref)>;
using BusAnswer = std::function<void(Bus, bool unavailable)>;
using FolderAnswer = std::function<void(const std::string&)>;

struct DesktopContext {
    GMainContext* context = folder_picker_linux::event_context();
    DesktopContext() { g_main_context_push_thread_default(context); }
    ~DesktopContext() { g_main_context_pop_thread_default(context); }
};

void open_session_bus(BusAnswer done) {
    GTask* task = g_task_new(nullptr, nullptr, [](GObject*, GAsyncResult* result, gpointer data) {
        const std::unique_ptr<BusAnswer> done(static_cast<BusAnswer*>(data));
        GError* error = nullptr;
        auto* bus = static_cast<GDBusConnection*>(g_task_propagate_pointer(G_TASK(result), &error));
        const bool unavailable = !bus && (!error || g_error_matches(error, G_IO_ERROR, G_IO_ERROR_NOT_FOUND) ||
                                          g_error_matches(error, G_IO_ERROR, G_IO_ERROR_CONNECTION_REFUSED));
        g_clear_error(&error);
        (*done)(Bus(bus, g_object_unref), unavailable);
    }, new BusAnswer(std::move(done)));

    const std::unique_ptr<char, decltype(&g_free)> address(
        g_dbus_address_get_for_bus_sync(G_BUS_TYPE_SESSION, nullptr, nullptr), g_free);
    if (!address) {
        g_task_return_pointer(task, nullptr, nullptr);
        g_object_unref(task);
        return;
    }

    // A private connection defaults to exit-on-close disabled.
    g_dbus_connection_new_for_address(address.get(), GDBusConnectionFlags(
        G_DBUS_CONNECTION_FLAGS_AUTHENTICATION_CLIENT | G_DBUS_CONNECTION_FLAGS_MESSAGE_BUS_CONNECTION),
        nullptr, nullptr, [](GObject*, GAsyncResult* result, gpointer data) {
            auto* task = G_TASK(data);
            GError* error = nullptr;
            auto* bus = g_dbus_connection_new_for_address_finish(result, &error);
            if (bus) g_task_return_pointer(task, bus, g_object_unref);
            else g_task_return_error(task, error);
            g_object_unref(task);
        }, task);
}

GVariant* open_file_args(const std::string& parent, const FolderRequest& request) {
    char* uuid = g_uuid_string_random();
    g_strdelimit(uuid, "-", '_');
    const std::string token = std::string("caliper_") + uuid;
    g_free(uuid);

    GVariantBuilder options;
    g_variant_builder_init(&options, G_VARIANT_TYPE_VARDICT);
    g_variant_builder_add(&options, "{sv}", "handle_token", g_variant_new_string(token.c_str()));
    g_variant_builder_add(&options, "{sv}", "directory", g_variant_new_boolean(true));
    g_variant_builder_add(&options, "{sv}", "multiple", g_variant_new_boolean(false));
    if (!request.prompt.empty())
        g_variant_builder_add(&options, "{sv}", "accept_label", g_variant_new_string(request.prompt.c_str()));
    if (!request.start.empty() && request.start.find('\0') == std::string::npos)
        g_variant_builder_add(&options, "{sv}", "current_folder", g_variant_new_bytestring(request.start.c_str()));
    const char* title = request.prompt == "Open" ? "Open Project" : "Choose Folder";
    return g_variant_new("(ssa{sv})", parent.c_str(), title, &options);
}

std::string response_folder(GVariant* response) {
    if (!g_variant_is_of_type(response, G_VARIANT_TYPE("(ua{sv})"))) return {};
    guint32 code;
    GVariant* results;
    g_variant_get(response, "(u@a{sv})", &code, &results);
    Variant owned_results(results, g_variant_unref);
    if (code != 0) return {};
    Variant uris(g_variant_lookup_value(results, "uris", G_VARIANT_TYPE_STRING_ARRAY), g_variant_unref);
    if (!uris || g_variant_n_children(uris.get()) != 1) return {};
    const char* uri;
    g_variant_get_child(uris.get(), 0, "&s", &uri);
    if (std::strpbrk(uri, "?#")) return {};
    char* host = nullptr;
    char* path = g_filename_from_uri(uri, &host, nullptr);
    std::string folder;
    if (path && (!host || g_ascii_strcasecmp(host, "localhost") == 0)) folder = path;
    g_free(path);
    g_free(host);
    return folder;
}

struct PortalRequest {
    using State = std::shared_ptr<PortalRequest>;

    std::string parent;
    FolderRequest request;
    FolderAnswer done;
    Bus bus{nullptr, g_object_unref};
    GCancellable* call = g_cancellable_new();
    guint watch = 0;
    guint response_subscription = 0;
    std::string handle;
    std::map<std::string, std::string> early_responses;

    ~PortalRequest() { g_clear_object(&call); }

    static void release(gpointer data) { delete static_cast<State*>(data); }

    void finish(std::string folder, bool unavailable = false) {
        auto fallback = std::exchange(request.unavailable, nullptr);
        auto answer = std::exchange(done, nullptr);
        if (response_subscription)
            g_dbus_connection_signal_unsubscribe(bus.get(), std::exchange(response_subscription, 0));
        if (watch) g_bus_unwatch_name(std::exchange(watch, 0));
        g_cancellable_cancel(call);
        if (unavailable && fallback) fallback();
        else if (answer) answer(folder);
    }

    static void portal_vanished(GDBusConnection* bus, const char*, gpointer data) {
        const auto state = *static_cast<State*>(data);
        if (state->response_subscription || !bus) {
            state->finish({}, !state->response_subscription);
            return;
        }

        // Confirm absence because the name watch also reports lookup failures.
        g_dbus_connection_call(
            bus, "org.freedesktop.DBus", "/org/freedesktop/DBus", "org.freedesktop.DBus", "GetNameOwner",
            g_variant_new("(s)", kPortal), G_VARIANT_TYPE("(s)"), G_DBUS_CALL_FLAGS_NONE, G_MAXINT, state->call,
            [](GObject* source, GAsyncResult* result, gpointer data) {
                const std::unique_ptr<State> state(static_cast<State*>(data));
                auto& request = **state;
                auto* bus = G_DBUS_CONNECTION(source);
                GError* error = nullptr;
                Variant reply(g_dbus_connection_call_finish(bus, result, &error), g_variant_unref);
                const bool absent = g_error_matches(error, G_DBUS_ERROR, G_DBUS_ERROR_NAME_HAS_NO_OWNER) ||
                                    g_dbus_connection_is_closed(bus);
                g_clear_error(&error);
                if (!reply && request.watch && !request.response_subscription) request.finish({}, absent);
            }, new State(state));
    }

    static void portal_appeared(GDBusConnection* bus, const char*, const char* owner, gpointer data) {
        const auto state = *static_cast<State*>(data);

        // Retain early responses from this owner until OpenFile identifies the request path.
        state->response_subscription = g_dbus_connection_signal_subscribe(
            bus, owner, kRequest, "Response", nullptr, nullptr, G_DBUS_SIGNAL_FLAGS_NONE,
            [](GDBusConnection*, const char*, const char* path, const char*, const char*,
               GVariant* response, gpointer data) {
                const auto request = *static_cast<State*>(data);
                if (request->handle.empty()) request->early_responses.try_emplace(path, response_folder(response));
                else if (request->handle == path) request->finish(response_folder(response));
            }, new State(state), release);
        g_dbus_connection_call(
            bus, owner, kPortalPath, "org.freedesktop.portal.FileChooser", "OpenFile",
            open_file_args(state->parent, state->request), G_VARIANT_TYPE("(o)"),
            G_DBUS_CALL_FLAGS_NONE, G_MAXINT, state->call,
            [](GObject* source, GAsyncResult* result, gpointer data) {
                const std::unique_ptr<State> state(static_cast<State*>(data));
                auto& request = **state;
                GError* error = nullptr;
                Variant reply(g_dbus_connection_call_finish(G_DBUS_CONNECTION(source), result, &error), g_variant_unref);
                const bool unavailable = g_error_matches(error, G_DBUS_ERROR, G_DBUS_ERROR_UNKNOWN_METHOD) ||
                                         g_error_matches(error, G_DBUS_ERROR, G_DBUS_ERROR_UNKNOWN_INTERFACE);
                g_clear_error(&error);
                if (!request.watch) return;
                if (!reply) {
                    request.finish({}, unavailable);
                    return;
                }
                const char* path;
                g_variant_get(reply.get(), "(&o)", &path);
                request.handle = path;
                const auto early = request.early_responses.find(path);
                if (early != request.early_responses.end()) request.finish(std::move(early->second));
                request.early_responses.clear();
            }, new State(state));
    }
};

}  // namespace

void folder_picker_linux::choose(const std::string& parent, const FolderRequest& request, FolderAnswer done) {
    DesktopContext context;
    auto state = std::make_shared<PortalRequest>();
    state->parent = parent;
    state->request = request;
    state->done = std::move(done);
    open_session_bus([state](Bus bus, bool unavailable) {
        if (!bus) {
            state->finish({}, unavailable);
            return;
        }
        state->bus = std::move(bus);
        state->watch = g_bus_watch_name_on_connection(
            state->bus.get(), kPortal, G_BUS_NAME_WATCHER_FLAGS_AUTO_START, PortalRequest::portal_appeared,
            PortalRequest::portal_vanished, new PortalRequest::State(state), PortalRequest::release);
    });
}

FolderChooser native_folder_chooser(GLFWwindow* window, bool hidden) {
    if (hidden) return [](const FolderRequest&, FolderAnswer) {};

    std::string parent;
#ifdef CALIPER_GLFW_X11
    if (window && glfwGetPlatform() == GLFW_PLATFORM_X11) {
        if (const Window xid = glfwGetX11Window(window)) {
            char handle[sizeof("x11:") + 2 * sizeof(xid)];
            std::snprintf(handle, sizeof(handle), "x11:%lx", xid);
            parent = handle;
        }
    }
#else
    (void)window;
#endif
    return [parent](const FolderRequest& request, FolderAnswer done) {
        folder_picker_linux::choose(parent, request, std::move(done));
    };
}

void poll_folder_picker_events() {
    DesktopContext context;
    while (g_main_context_iteration(context.context, false)) {}
}

void reveal_in_file_manager(const std::string& folder, std::function<void(bool)> done) {
    DesktopContext context;
    open_session_bus([folder, done = std::move(done)](Bus bus, bool) mutable {
        char* uri = bus && folder.find('\0') == std::string::npos
            ? g_filename_to_uri(folder.c_str(), nullptr, nullptr) : nullptr;
        if (!uri) {
            done(false);
            return;
        }
        const char* uris[] = {uri, nullptr};
        g_dbus_connection_call(
            bus.get(), kFileManager, "/org/freedesktop/FileManager1", kFileManager, "ShowItems",
            g_variant_new("(^ass)", uris, ""), G_VARIANT_TYPE_UNIT, G_DBUS_CALL_FLAGS_NONE, G_MAXINT, nullptr,
            [](GObject* source, GAsyncResult* result, gpointer data) {
                const std::unique_ptr<std::function<void(bool)>> done(static_cast<std::function<void(bool)>*>(data));
                Variant reply(g_dbus_connection_call_finish(G_DBUS_CONNECTION(source), result, nullptr), g_variant_unref);
                (*done)(static_cast<bool>(reply));
            }, new std::function<void(bool)>(std::move(done)));
        g_free(uri);
    });
}

}  // namespace caliper_host
