// The Linux implementation of KeyStore: the freedesktop Secret Service through
// libsecret, the reference client of the Secret Service API. A key is an item
// of the default collection (the login keyring, as the macOS store uses the
// login keychain), with the names of the Keychain item:
//   label    "Caliper agent key (<provider>)"
//   service  "caliper.agent-keys"
//   account  the provider id, so each provider has an item of its own
// under the schema ai.caliperapp.caliper.AgentKey, whose name libsecret keeps
// in the item's xdg:schema attribute.
//
// The store loads libsecret-1.so.0 (0.19 or later) at run time, as Chromium's
// Linux key storage does, thus the app also starts on a system without
// libsecret. Without the library, or when no Secret Service answers a search,
// every call fails with keystore.unsupported, as on a system without a
// credential store. A locked keyring makes the Secret Service show its own
// unlock prompt. Every Error names the message of the Secret Service and never
// the key, and secret_password_free() clears libsecret's copy of a key that it
// read. Compiled on Linux with CALIPER_WITH_SECRET_SERVICE.
#include <caliper_builder/agent/key_store.h>

#include "caliper_codes.gen.h"

#include <dlfcn.h>
#include <libsecret/secret.h>

#include <cstring>
#include <string>

namespace caliper_builder::agent {

namespace {

// The libsecret calls of the store and the GLib calls that free their results.
// The GLib calls come from the dependencies of libsecret-1.so.0, thus nothing
// links GLib for the store.
struct Libsecret {
    decltype(&::secret_password_store_sync) store = nullptr;
    decltype(&::secret_password_lookup_sync) lookup = nullptr;
    decltype(&::secret_password_clear_sync) clear = nullptr;
    decltype(&::secret_password_search_sync) search = nullptr;
    decltype(&::secret_password_free) free_password = nullptr;
    decltype(&::g_list_free_full) free_list = nullptr;
    decltype(&::g_object_unref) unref = nullptr;
    decltype(&::g_error_free) free_error = nullptr;
};

template <typename Function>
bool resolve(void* handle, const char* name, Function* out) {
    void* symbol = dlsym(handle, name);
    *out = reinterpret_cast<Function>(symbol);
    return symbol != nullptr;
}

// Loads libsecret once with Chromium's flags (RTLD_NOW | RTLD_GLOBAL). The
// handle stays open. nullptr when the library or one of its calls is missing;
// secret_password_search_sync() came in libsecret 0.19.
const Libsecret* libsecret() {
    static const Libsecret* const loaded = []() -> const Libsecret* {
        void* handle = dlopen("libsecret-1.so.0", RTLD_NOW | RTLD_GLOBAL);
        if (!handle) return nullptr;
        Libsecret lib;
        if (!resolve(handle, "secret_password_store_sync", &lib.store) ||
            !resolve(handle, "secret_password_lookup_sync", &lib.lookup) ||
            !resolve(handle, "secret_password_clear_sync", &lib.clear) ||
            !resolve(handle, "secret_password_search_sync", &lib.search) ||
            !resolve(handle, "secret_password_free", &lib.free_password) ||
            !resolve(handle, "g_list_free_full", &lib.free_list) || !resolve(handle, "g_object_unref", &lib.unref) ||
            !resolve(handle, "g_error_free", &lib.free_error)) {
            dlclose(handle);
            return nullptr;
        }
        static const Libsecret kept = lib;
        return &kept;
    }();
    return loaded;
}

// The two attributes of the Keychain item. SECRET_SCHEMA_NONE: a search
// matches only items of this schema.
const SecretSchema kSchema = {
    "ai.caliperapp.caliper.AgentKey",
    SECRET_SCHEMA_NONE,
    {{"service", SECRET_SCHEMA_ATTRIBUTE_STRING},
     {"account", SECRET_SCHEMA_ATTRIBUTE_STRING},
     {nullptr, SECRET_SCHEMA_ATTRIBUTE_STRING}},
};

Error no_library() {
    return {caliper_codes::kKeystoreUnsupported,
            "Caliper keeps keys in the Secret Service through libsecret 0.19 or later (libsecret-1.so.0), and this "
            "system has none."};
}

Error no_service() {
    return {caliper_codes::kKeystoreUnsupported,
            "No Secret Service answers on the session bus, thus Caliper cannot keep a key on this system."};
}

// The message of a GError, which it frees.
std::string take_message(const Libsecret& lib, GError* error) {
    if (!error) return "no reason given";
    std::string message = error->message ? error->message : "no reason given";
    lib.free_error(error);
    return message;
}

// Whether the provider has an item, by a search that requests no unlock and
// loads no secret. GNOME Keyring then shows no prompt, but KeePassXC unlocks a
// database before a search by default. A failed search means that no Secret
// Service answers, as in Chromium's availability check.
KeyPresence find(const Libsecret& lib, const std::string& provider) {
    GError* error = nullptr;
    GList* items = lib.search(&kSchema, SECRET_SEARCH_NONE, nullptr, &error, "service", kKeychainService, "account",
                              provider.c_str(), nullptr);
    if (error) {
        lib.free_error(error);
        lib.free_list(items, lib.unref);
        return {no_service(), false};
    }
    const bool present = items != nullptr;
    lib.free_list(items, lib.unref);
    return {{}, present};
}

// The Error of a failed call: keystore.unsupported when no Secret Service
// answers a search either, otherwise keystore.failed with its message.
Error call_error(const Libsecret& lib, GError* error, const char* action, const std::string& provider) {
    const std::string message = take_message(lib, error);
    if (find(lib, provider).error) return no_service();
    return {caliper_codes::kKeystoreFailed,
            std::string("The Secret Service could not ") + action + " the key (" + message + ")."};
}

class SecretServiceKeyStore final : public KeyStore {
protected:
    Error do_set(const std::string& provider, const std::string& key) override {
        const Libsecret* lib = libsecret();
        if (!lib) return no_library();
        const std::string label = "Caliper agent key (" + provider + ")";
        GError* error = nullptr;
        // An item with the same attributes is replaced.
        if (!lib->store(&kSchema, SECRET_COLLECTION_DEFAULT, label.c_str(), key.c_str(), nullptr, &error, "service",
                        kKeychainService, "account", provider.c_str(), nullptr))
            return call_error(*lib, error, "store", provider);
        return {};
    }

    KeyPresence do_has(const std::string& provider) override {
        const Libsecret* lib = libsecret();
        if (!lib) return {no_library(), false};
        return find(*lib, provider);
    }

    Error do_remove(const std::string& provider) override {
        const Libsecret* lib = libsecret();
        if (!lib) return no_library();
        // libsecret removes unlocked items only, thus a search unlocks the
        // provider's item first, with the unlock prompt of a locked keyring.
        // The Python keyring library's SecretService backend also unlocks
        // before it deletes, and fails when the keyring stays locked.
        GError* error = nullptr;
        const auto unlock = static_cast<SecretSearchFlags>(SECRET_SEARCH_ALL | SECRET_SEARCH_UNLOCK);
        GList* items = lib->search(&kSchema, unlock, nullptr, &error, "service", kKeychainService, "account",
                                   provider.c_str(), nullptr);
        const bool present = items != nullptr;
        lib->free_list(items, lib->unref);
        if (error) return call_error(*lib, error, "remove", provider);
        if (!present) return {};
        if (lib->clear(&kSchema, nullptr, &error, "service", kKeychainService, "account", provider.c_str(), nullptr))
            return {};
        if (error) return call_error(*lib, error, "remove", provider);
        return {caliper_codes::kKeystoreFailed, "The Secret Service kept the key, because its keyring stays locked."};
    }

    Error do_read(const std::string& provider, std::string* out) override {
        const Libsecret* lib = libsecret();
        if (!lib) return no_library();
        GError* error = nullptr;
        gchar* key = lib->lookup(&kSchema, nullptr, &error, "service", kKeychainService, "account", provider.c_str(),
                                 nullptr);
        if (error) {
            if (key) lib->free_password(key);
            return call_error(*lib, error, "read", provider);
        }
        if (!key) {
            // An item that stays locked, as after a dismissed unlock prompt,
            // gives no key either.
            const KeyPresence p = find(*lib, provider);
            if (p.error) return p.error;
            if (p.present)
                return {caliper_codes::kKeystoreFailed, "The Secret Service did not return the key, because its keyring stays locked."};
            return {caliper_codes::kKeystoreNotFound, "No key is set for " + provider + "."};
        }
        const std::size_t size = std::strlen(key);
        Error result;
        if (size == 0 || size > kMaxKeyBytes)
            result = {caliper_codes::kKeystoreBadKey, "The stored key is not well formed; enter it again."};
        else
            out->assign(key, size);
        lib->free_password(key);
        return result;
    }
};

}  // namespace

std::unique_ptr<KeyStore> make_system_key_store() {
    return std::make_unique<SecretServiceKeyStore>();
}

}  // namespace caliper_builder::agent
