#pragma once
// The reads of the snapshot decoders (panel_snapshot.cpp, page_snapshot.cpp): each read names the
// first field that is missing or of another type in `why`, with its path, and then gives false.
#include <caliper_builder/error.h>
#include <caliper_builder/loaders/tensor.h>
#include <caliper_builder/session/panel_snapshot.h>

#include <nlohmann/json.hpp>

#include <optional>
#include <string>
#include <utility>

namespace caliper_builder::snapshot_internal {

using nlohmann::json;

struct Reader {
    std::string why;

    bool fail(const std::string& path, const std::string& what) {
        if (why.empty()) why = path + ": " + what;
        return false;
    }
    const json* field(const json& o, const char* key, const std::string& path) {
        const auto it = o.find(key);
        if (it == o.end()) {
            fail(path + "." + key, "missing");
            return nullptr;
        }
        return &*it;
    }
    bool str(const json& o, const char* key, const std::string& path, std::string* out) {
        const json* v = field(o, key, path);
        if (!v) return false;
        if (!v->is_string()) return fail(path + "." + key, "not a string");
        *out = v->get<std::string>();
        return true;
    }
    bool optional_str(const json& o, const char* key, const std::string& path, std::string* out) {
        const auto it = o.find(key);
        if (it == o.end() || it->is_null()) {
            out->clear();
            return true;
        }
        if (!it->is_string()) return fail(path + "." + key, "not a string");
        *out = it->get<std::string>();
        return true;
    }
    bool boolean(const json& o, const char* key, const std::string& path, bool* out) {
        const json* v = field(o, key, path);
        if (!v) return false;
        if (!v->is_boolean()) return fail(path + "." + key, "not a boolean");
        *out = v->get<bool>();
        return true;
    }
    bool number(const json& o, const char* key, const std::string& path, double* out) {
        const json* v = field(o, key, path);
        if (!v) return false;
        if (!v->is_number()) return fail(path + "." + key, "not a number");
        *out = v->get<double>();
        return true;
    }
    // A field that must be an object, or an array.
    const json* object(const json& o, const char* key, const std::string& path) {
        const json* v = field(o, key, path);
        if (v && !v->is_object()) {
            fail(path + "." + key, "not an object");
            return nullptr;
        }
        return v;
    }
    const json* array(const json& o, const char* key, const std::string& path) {
        const json* v = field(o, key, path);
        if (v && !v->is_array()) {
            fail(path + "." + key, "not an array");
            return nullptr;
        }
        return v;
    }
    template <class T>
    bool integer(const json& o, const char* key, const std::string& path, T* out) {
        const json* v = field(o, key, path);
        if (!v) return false;
        if (!v->is_number_integer()) return fail(path + "." + key, "not an integer");
        *out = v->get<T>();
        return true;
    }
    template <class T>
    bool optional_integer(const json& o, const char* key, const std::string& path, std::optional<T>* out) {
        const auto it = o.find(key);
        if (it == o.end() || it->is_null()) {
            out->reset();
            return true;
        }
        if (!it->is_number_integer()) return fail(path + "." + key, "not an integer");
        *out = it->get<T>();
        return true;
    }
    bool error(const json& o, const std::string& path, Error* out) {
        const auto it = o.find("error");
        if (it == o.end() || it->is_null()) {
            *out = Error();
            return true;
        }
        if (!it->is_object()) return fail(path + ".error", "not an object");
        Error e;
        if (!str(*it, "code", path + ".error", &e.code) || !str(*it, "message", path + ".error", &e.message) ||
            !str(*it, "where", path + ".error", &e.where))
            return false;
        *out = std::move(e);
        return true;
    }
    bool tensor(const json& o, const char* key, const std::string& path, TensorData* out) {
        const auto it = o.find(key);
        if (it == o.end() || it->is_null()) {
            *out = TensorData();
            return true;
        }
        std::string w;
        if (!tensor_from_snapshot_json(*it, out, &w)) return fail(path + "." + key, w);
        return true;
    }
};

}  // namespace caliper_builder::snapshot_internal
