#include "session_state_files.h"

#include "caliper_versions.gen.h"
#include "util.h"
#include <caliper_builder/commands/schema.h>
#include <caliper_builder/commands/sha256.h>
#include <caliper_builder/loaders/paths.h>

#include <map>
#include <regex>
#include <set>
#include <stdexcept>

namespace caliper_builder::session_detail {
namespace {

namespace fs = std::filesystem;
using nlohmann::json;

void regular_path(const fs::path& path) {
    if (fs::is_symlink(fs::symlink_status(path)) || touches_protected_file(path.u8string()))
        throw std::runtime_error("Unsafe session path: " + path.filename().u8string());
}

bool digest_name(const std::string& s) {
    return s.size() == 64 && s.find_first_not_of("0123456789abcdef") == std::string::npos;
}

std::string read(const fs::path& path, std::size_t limit) {
    regular_path(path);
    std::string text;
    if (Error e = read_file_bounded(path.u8string(), limit, &text))
        throw std::runtime_error(path.filename().u8string() + ": " + e.message);
    return text;
}

bool contains_text(const fs::path& path, const std::string& expected) {
    std::string found;
    return fs::is_regular_file(path) && !read_file_bounded(path.u8string(), expected.size(), &found) && found == expected;
}

void write(const fs::path& path, const std::string& text, const std::function<void()>& before_rename = {}) {
    regular_path(path);
    if (Error e = write_file_atomic(path.u8string(), text, before_rename)) throw std::runtime_error(e.message);
}

template<typename F>
void visit_text(json& value, const F& visit, std::size_t& nodes) {
    nodes += 1 + (value.is_object() ? value.size() : 0);
    if (nodes > kSessionStateNodes) throw std::runtime_error("The session state has too many JSON nodes.");
    if (value.is_string()) visit(value.get_ref<std::string&>());
    else if (value.is_structured())
        for (auto& child : value) visit_text(child, visit, nodes);
}

void consume(std::size_t& left, std::size_t bytes) {
    if (bytes > left) throw std::runtime_error("The session state exceeds its size limit.");
    left -= bytes;
}

// write_file_atomic leaves its sibling temporary file behind if the process dies before rename.
template<typename References>
void collect_unused(const fs::path& folder, const References& referenced) {
    static const std::regex manifest_temp(R"(^\.state\.json\.tmp-[0-9]+-[0-9]+$)");
    static const std::regex blob_temp(R"(^\.[0-9a-f]{64}\.tmp-[0-9]+-[0-9]+$)");
    const auto blobs = folder / "blobs";
    for (const auto& dir : {folder, blobs}) {
        regular_path(dir);
        if (!fs::exists(dir)) continue;
        for (const auto& item : fs::directory_iterator(dir)) {
            if (!fs::is_regular_file(item.symlink_status())) continue;
            const auto name = item.path().filename().u8string();
            const bool unused = dir == blobs && digest_name(name) && !referenced.count(name);
            if (unused || std::regex_match(name, dir == blobs ? blob_temp : manifest_temp)) {
                regular_path(item.path());
                fs::remove(item.path());
            }
        }
    }
}

}  // namespace

void publish_state(const fs::path& folder, json manifest,
                   const std::function<void()>& before_rename) {
    regular_path(folder);
    const fs::path blobs = folder / "blobs";
    regular_path(blobs);
    fs::create_directories(blobs);
    std::set<std::string> used;
    std::size_t left = kSessionStateBytes;
    std::size_t nodes = 0;
    visit_text(manifest, [&](std::string& s) {
        // A reference holds '@' and a SHA-256 digest. It must be smaller than its text.
        if (s.size() > 65) {
            consume(left, s.size());
            const std::string hash = command_sha256_hex(s);
            if (used.insert(hash).second) {
                const auto path = blobs / hash;
                regular_path(path);
                if (!contains_text(path, s)) write(path, s);
            }
            s = "@" + hash;
        } else if (!s.empty() && s.front() == '@') {
            s.insert(0, 1, '@');
        }
    }, nodes);
    const std::string text = manifest.dump();
    consume(left, text.size());
    // Persist the blob names and the session directory before replacing the manifest.
    sync_checkpoint_directory(blobs);
    sync_checkpoint_directory(folder);
    sync_checkpoint_directory(folder.parent_path());
    write(folder / "state.json", text, before_rename);
    sync_checkpoint_directory(folder);
    collect_unused(folder, used);
}

json load_state(const fs::path& folder, std::string& cleanup_error) {
    regular_path(folder);
    const fs::path path = folder / "state.json";
    regular_path(path);
    std::map<std::string, std::string> cache;
    auto clean = [&] {
        try {
            collect_unused(folder, cache);
        } catch (const std::exception& e) {
            cleanup_error = e.what();  // Cleanup does not invalidate the last complete checkpoint.
        }
    };
    if (!fs::exists(path)) {
        if (fs::exists(folder)) clean();  // An interruption can precede the first manifest.
        return nullptr;
    }
    std::size_t left = kSessionStateBytes;
    const std::string text = read(path, left);
    consume(left, text.size());
    // Allow the state and record envelopes around a command argument.
    std::size_t nodes = 0;
    auto parse_budget = [&](int depth, json::parse_event_t event, json&) {
        if (event != json::parse_event_t::object_end && event != json::parse_event_t::array_end &&
            ++nodes > kSessionStateNodes)
            throw std::runtime_error("The session state has too many JSON nodes.");
        if (depth > int(CommandSchemaLimits::max_value_depth) + 8)
            throw std::runtime_error("The session state nests too deeply.");
        return true;
    };
    json manifest = json::parse(text, parse_budget);
    if (!manifest.is_object() || !manifest.at("version").is_number_unsigned() ||
        manifest.at("version") != caliper_versions::kSessionState)
        throw std::runtime_error("Unsupported session state version.");
    const fs::path blobs = folder / "blobs";
    regular_path(blobs);
    nodes = 0;
    visit_text(manifest, [&](std::string& s) {
        if (s.empty() || s[0] != '@') return;
        if (s.size() > 1 && s[1] == '@') {
            s.erase(0, 1);
            return;
        }
        const auto hash = s.substr(1);
        if (!digest_name(hash)) throw std::runtime_error("Invalid session blob reference.");
        auto [it, fresh] = cache.try_emplace(hash);
        if (fresh) {
            if (!fs::is_regular_file(fs::symlink_status(blobs / hash)))
                throw std::runtime_error("Missing or invalid session blob: " + hash);
            it->second = read(blobs / hash, left);
            if (command_sha256_hex(it->second) != hash) throw std::runtime_error("Incorrect blob digest: " + hash);
        }
        consume(left, it->second.size());
        s = it->second;
    }, nodes);
    clean();
    return manifest;
}

void quarantine_state(const fs::path& folder) {
    regular_path(folder);
    const fs::path path = folder / "state.json";
    regular_path(path);
    if (!fs::is_regular_file(path)) return;
    fs::path bad = folder / "state.json.bad";
    for (unsigned i = 1; fs::exists(fs::symlink_status(bad)); ++i)
        bad = folder / ("state.json.bad." + std::to_string(i));
    regular_path(bad);
    fs::rename(path, bad);
}

}  // namespace caliper_builder::session_detail
