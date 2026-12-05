#include "demo_files.h"

#include "../../builder/workspace_files.h"
#include "net/json.h"
#include "sha256.h"

#include <algorithm>
#include <iterator>
#include <map>
#include <set>
#include <vector>

namespace caliper_host {

namespace fs = std::filesystem;

namespace {
// A folder with more entries is not checked, and it stays where it is.
constexpr std::size_t kMaxCheckedEntries = 4096;
// An unchanged instrument that left the bundle moves here, out of the instrument scan, before it is deleted.
constexpr char kRemovalPrefix[] = "caliper-removing-";

// Files that Finder and Windows Explorer write into a folder that a person only looked at.
bool system_file(const fs::path& name) {
    return name == ".DS_Store" || name == "Thumbs.db" || name == "desktop.ini";
}

// A blueprint can pin a whole version. Keep its files together if any member is local.
fs::path ownership_path(const fs::path& path) {
    auto end = path.begin();
    if (*end != "pieces" && *end != "instruments") return path;
    const bool piece = *end == "pieces";
    fs::path group = *end++;
    if (end != path.end()) group /= *end++;
    if (piece && end != path.end()) group /= *end;
    return group;
}

std::string relative_name(const fs::path& path) {
    const auto utf8 = path.generic_u8string();
    return {utf8.begin(), utf8.end()};
}

fs::path utf8_path(const std::string& name) { return fs::path(std::u8string(name.begin(), name.end())); }

std::error_code previous_digests(const fs::path& root, const fs::path& workspace,
                                 std::map<std::string, std::string>& digests, std::set<std::string>& removed) {
    std::string text;
    auto ec = caliper_workspace::read_regular(root, workspace / caliper_workspace::kBundledFiles,
                                              caliper_workspace::kBundledFilesBytes, text);
    if (ec) return ec;
    caliper_net::Json list;
    if (!caliper_net::Json::parse(text.data(), text.size(), &list, nullptr) || !list.is_object())
        return std::make_error_code(std::errc::invalid_argument);
    for (const auto& [name, value] : list.members()) {
        if (name == caliper_workspace::kRemovedInstruments) {
            if (!value.is_array()) return std::make_error_code(std::errc::invalid_argument);
            for (const auto& id : value.items()) {
                if (!id.is_string()) return std::make_error_code(std::errc::invalid_argument);
                removed.insert(id.as_string());
            }
            continue;
        }
        const auto& digest = value.as_string();
        if (!value.is_string() || !caliper_workspace::valid_bundled_file(name, digest))
            return std::make_error_code(std::errc::invalid_argument);
        digests.emplace(name, digest);
    }
    return {};
}

std::error_code file_digest(const fs::path& root, const fs::path& relative, std::string& digest) {
    return caliper_workspace::read_regular(root, relative, [&](FILE* in, std::uintmax_t size) -> std::error_code {
        digest = copy_and_hash_file(in, nullptr, size);
        if (digest.empty()) return std::make_error_code(std::errc::io_error);
        return {};
    });
}

// The id of an instrument folder group, in the form the session accepts: [a-z][a-z0-9_-]{0,63}.
// Empty for every other group.
std::string instrument_id(const fs::path& group) {
    auto part = group.begin();
    if (part == group.end() || *part != "instruments" || ++part == group.end() || std::next(part) != group.end())
        return {};
    const auto id = relative_name(*part);
    if (id.empty() || id.size() > 64 || id[0] < 'a' || id[0] > 'z') return {};
    for (const char c : id)
        if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-')) return {};
    return id;
}

enum class Leftover { gone, unchanged, changed };

// A folder is unchanged when it holds exactly the listed files, and each file has its listed digest.
// An extra or missing file, a link, an unreadable entry or a different digest makes it the person's.
// A system file of the file browser is not an edit. `at` is where the folder is now, and `listed_at` is
// the folder the list names, which differs while the folder waits for its removal.
Leftover check_leftover(const fs::path& root, const fs::path& workspace, const fs::path& at,
                        const fs::path& listed_at, const std::map<std::string, std::string>& listed) {
    const auto base = root / workspace;
    std::error_code ec;
    const auto status = fs::symlink_status(base / at, ec);
    if (status.type() == fs::file_type::not_found) return Leftover::gone;
    if (ec || !fs::is_directory(status)) return Leftover::changed;
    std::set<std::string> parents;
    for (const auto& item : listed)
        for (auto parent = utf8_path(item.first).parent_path(); parent != listed_at && parent.has_relative_path();
             parent = parent.parent_path())
            parents.insert(relative_name(parent));
    std::size_t found = 0, seen = 0;
    for (fs::recursive_directory_iterator it(base / at, fs::directory_options::none, ec), end;
         !ec && it != end; it.increment(ec)) {
        if (++seen > kMaxCheckedEntries) return Leftover::changed;
        std::error_code entry_ec;
        const auto entry = it->symlink_status(entry_ec);
        if (entry_ec) return Leftover::changed;
        const auto name = relative_name(listed_at / it->path().lexically_relative(base / at));
        if (fs::is_directory(entry)) {
            if (!parents.count(name)) return Leftover::changed;
            continue;
        }
        if (fs::is_regular_file(entry) && !listed.count(name) && system_file(it->path().filename())) continue;
        if (!fs::is_regular_file(entry) || !listed.count(name)) return Leftover::changed;
        ++found;
    }
    if (ec || found != listed.size()) return Leftover::changed;
    for (const auto& [name, digest] : listed) {
        std::string actual;
        if (file_digest(root, workspace / at / utf8_path(name).lexically_relative(listed_at), actual) || actual != digest)
            return Leftover::changed;
    }
    return Leftover::unchanged;
}

// removed: the folder is gone. kept: the folder is back in place as the person's. intact: the folder could not
// be moved, and it is still whole in place. partial: the folder left instruments/, and its delete stopped early.
enum class Removal { removed, kept, intact, partial };

// Deletes an unchanged instrument folder without ever leaving half of it in instruments/. One rename takes
// the folder out of the instrument scan. The check runs again on the renamed folder, because a person can
// edit it between the first check and the rename. A folder that changed in that time moves back. Only a folder
// that passed both checks is deleted, and a delete that stops early leaves its rest outside instruments/.
Removal remove_unchanged(const fs::path& root, const fs::path& workspace, const std::string& id,
                         const std::map<std::string, std::string>& listed, std::error_code& error) {
    using namespace caliper_workspace;
    const auto folder = fs::path("instruments") / utf8_path(id);
    const auto waiting = fs::path("instruments") / ".staging" / (kRemovalPrefix + id);
    if ((error = ensure_directory(root, workspace / "instruments" / ".staging"))) return Removal::intact;
    if ((error = move_directory(root, workspace / folder, workspace / waiting))) return Removal::intact;
    if (check_leftover(root, workspace, waiting, folder, listed) != Leftover::unchanged) {
        error = move_directory(root, workspace / waiting, workspace / folder);
        return error ? Removal::partial : Removal::kept;
    }
    fs::remove_all(root / workspace / waiting, error);
    return error ? Removal::partial : Removal::removed;
}
}  // namespace

bool publish_demo_files(const fs::path& source, const fs::path& demos_root, const fs::path& workspace,
                        const std::set<fs::path>& files, const std::set<fs::path>& folders, std::string* error,
                        const std::function<void(const std::string&)>& on_skip, const DemoFileNote& on_note) {
    using namespace caliper_workspace;
    auto fail = [&](const fs::path& path, const std::error_code& ec) {
        if (error) *error = "cannot publish " + path.string() + " (symbolic links are refused): " + ec.message();
        return false;
    };
    auto note = [&](const char* event, const std::string& detail) {
        if (on_note) on_note(event, detail);
    };
    if (auto ec = ensure_directory(demos_root, workspace)) return fail(workspace, ec);
    std::error_code ec;
    WorkspaceLock lock(demos_root, ec, workspace);
    if (ec) return fail(workspace, ec);
    std::map<std::string, std::string> previous;
    std::set<std::string> removed;
    const auto list_error = previous_digests(demos_root, workspace, previous, removed);
    const bool missing_list = list_error == std::errc::no_such_file_or_directory;
    if (list_error && !missing_list) return fail(kBundledFiles, list_error);
    std::set<fs::path> skipped, groups;
    for (const auto& rel : files) {
        if (*rel.begin() == ".caliper-files.lock" || *rel.begin() == kBundledFiles ||
            (*rel.begin() == "instruments" && std::next(rel.begin()) != rel.end() && *std::next(rel.begin()) == ".staging"))
            return fail(rel, std::make_error_code(std::errc::invalid_argument));
        groups.insert(ownership_path(rel));
        if (missing_list) continue;
        std::string digest;
        ec = file_digest(demos_root, workspace / rel, digest);
        if (ec == std::errc::no_such_file_or_directory) continue;
        if (ec) return fail(rel, ec);
        const auto old = previous.find(relative_name(rel));
        if (old != previous.end() && digest == old->second) continue;
        // A file that holds the bundled bytes already is left from an update that stopped before its list.
        std::string bundled;
        if (auto source_error = file_digest(source, rel, bundled)) return fail(rel, source_error);
        if (digest != bundled) skipped.insert(ownership_path(rel));
    }
    if (on_skip)
        for (const auto& path : skipped) on_skip(relative_name(path));
    for (const auto& folder : folders) {
        if (skipped.count(ownership_path(folder))) continue;
        if (auto error = ensure_directory(demos_root, workspace / folder)) return fail(folder, error);
    }
    std::vector<caliper_net::Json::Member> entries;
    for (const auto& rel : files) {
        if (skipped.count(ownership_path(rel))) continue;
        std::string digest;
        ec = copy_regular(source, rel, demos_root, workspace / rel, [&](FILE* in, FILE* out, std::uintmax_t size) {
            digest = copy_and_hash_file(in, out, size);
            return !digest.empty();
        });
        if (ec) return fail(rel, ec);
        entries.emplace_back(relative_name(rel), std::move(digest));
    }
    // A skipped group keeps the digests it was published with, so that a later update can still tell its
    // unchanged files from the person's changes.
    std::map<std::string, std::map<std::string, std::string>> leaving;
    for (const auto& [name, digest] : previous) {
        const auto rel = utf8_path(name);
        const auto group = ownership_path(rel);
        if (skipped.count(group)) entries.emplace_back(name, digest);
        if (groups.count(group) || rel == group) continue;
        // Piece versions and other files that left the bundle stay in place, as before.
        const auto id = instrument_id(group);
        if (!id.empty()) leaving[id].emplace(name, digest);
    }
    // An id stays in the removed list only while its folder is absent and the bundle does not have it again.
    for (auto it = removed.begin(); it != removed.end();) {
        std::error_code folder_error;
        // The rest of a delete that stopped early is deleted now.
        if (instrument_id(fs::path("instruments") / utf8_path(*it)) == *it)
            fs::remove_all(demos_root / workspace / "instruments" / ".staging" / (kRemovalPrefix + *it), folder_error);
        const bool again = instrument_id(fs::path("instruments") / utf8_path(*it)) != *it ||
                           fs::symlink_status(demos_root / workspace / "instruments" / utf8_path(*it), folder_error).type() !=
                               fs::file_type::not_found ||
                           std::any_of(groups.begin(), groups.end(), [&](const fs::path& group) { return instrument_id(group) == *it; });
        it = again ? removed.erase(it) : std::next(it);
    }
    auto write_list = [&](std::vector<caliper_net::Json::Member> members) {
        if (!removed.empty()) {
            auto ids = caliper_net::Json::array();
            for (const auto& id : removed) ids.push(id);
            members.emplace_back(kRemovedInstruments, std::move(ids));
        }
        const auto text = caliper_net::Json::object_of(std::move(members)).dump() + "\n";
        if (text.size() > kBundledFilesBytes) return std::make_error_code(std::errc::file_too_large);
        return write_regular(demos_root, workspace / kBundledFiles, text);
    };
    // First pass: find the folders that are certainly unchanged.
    std::map<std::string, std::map<std::string, std::string>> unchanged;
    for (const auto& [id, listed] : leaving) {
        const auto folder = fs::path("instruments") / utf8_path(id);
        const auto state = check_leftover(demos_root, workspace, folder, folder, listed);
        if (state == Leftover::gone) continue;  // deleted by an earlier update that stopped, or by the person
        if (state == Leftover::changed) {
            note("demo instrument kept", relative_name(folder));
            continue;
        }
        unchanged.emplace(id, listed);
    }
    // The list names the ids before any delete starts, so that an update that stops after a delete still
    // tells a saved session that the update removed the instrument. The old entries stay until the end.
    if (!unchanged.empty()) {
        auto before = entries;
        for (const auto& [id, listed] : leaving)
            for (const auto& [name, digest] : listed) before.emplace_back(name, digest);
        const auto old_removed = removed;
        for (const auto& item : unchanged) removed.insert(item.first);
        const auto list_ec = write_list(std::move(before));
        removed = old_removed;
        if (list_ec) return fail(kBundledFiles, list_ec);
    }
    // Second pass: delete them.
    for (const auto& [id, listed] : unchanged) {
        const auto folder = fs::path("instruments") / utf8_path(id);
        std::error_code removal_error;
        switch (remove_unchanged(demos_root, workspace, id, listed, removal_error)) {
            case Removal::removed:
                removed.insert(id);
                note("demo instrument deleted", relative_name(folder));
                break;
            case Removal::kept:
                note("demo instrument kept", relative_name(folder));
                break;
            case Removal::intact:
                // The list keeps the entries, so that the next update tries again.
                note("demo delete failed", relative_name(folder) + ": " + removal_error.message());
                for (const auto& [name, digest] : listed) entries.emplace_back(name, digest);
                break;
            case Removal::partial:
                // The folder is out of instruments/, so no tab can open half of it. The next update deletes the rest.
                removed.insert(id);
                note("demo delete incomplete", relative_name(folder) + ": " + removal_error.message());
                break;
        }
    }
    ec = write_list(std::move(entries));
    return !ec || fail(kBundledFiles, ec);
}

}  // namespace caliper_host
