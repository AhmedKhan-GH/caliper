#include "demo_files.h"

#include "../../builder/workspace_files.h"
#include "net/json.h"
#include "sha256.h"

#if CALIPER_HOST_BLUEPRINT_RUNTIME
#include <caliper_builder/blueprint/format.h>
#endif

#include <algorithm>
#include <iterator>
#include <map>
#include <set>
#include <string_view>
#include <vector>

namespace caliper_host {

namespace fs = std::filesystem;

namespace {
// A folder with more entries is not checked, and it stays where it is.
constexpr std::size_t kMaxCheckedEntries = 4096;
// An unchanged instrument that left the bundle moves here, out of the instrument scan, before it is deleted.
constexpr char kRemovalPrefix[] = "caliper-removing-";
using BlueprintRefreshes = std::map<std::string, std::map<std::string, std::string>>;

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
                                 std::map<std::string, std::string>& digests, std::set<std::string>& removed,
                                 BlueprintRefreshes* refreshed = nullptr, std::string* raw_text = nullptr) {
    std::string text;
    auto ec = caliper_workspace::read_regular(root, workspace / caliper_workspace::kBundledFiles,
                                              caliper_workspace::kBundledFilesBytes, text);
    if (ec) return ec;
    caliper_net::Json list;
    if (!caliper_net::Json::parse(text.data(), text.size(), &list, nullptr) || !list.is_object())
        return std::make_error_code(std::errc::invalid_argument);
    const std::string_view removed_prefix = caliper_workspace::kRemovedPrefix;
    const std::string_view refresh_prefix = caliper_workspace::kRefreshedPrefix;
    for (const auto& [name, value] : list.members()) {
        const auto& digest = value.as_string();
        if (!value.is_string() || !caliper_workspace::valid_bundled_file(name, digest))
            return std::make_error_code(std::errc::invalid_argument);
        if (name.compare(0, removed_prefix.size(), removed_prefix) == 0) {
            removed.insert(name.substr(removed_prefix.size()));
            continue;
        }
        if (name.compare(0, refresh_prefix.size(), refresh_prefix) == 0) {
            const auto separator = refresh_prefix.size() + 64;
            if (name.size() <= separator || name[separator] != '/')
                return std::make_error_code(std::errc::invalid_argument);
            const auto path = name.substr(separator + 1);
            const auto canonical_digest = name.substr(refresh_prefix.size(), 64);
            if (!caliper_workspace::valid_bundled_file(path, canonical_digest))
                return std::make_error_code(std::errc::invalid_argument);
            if (refreshed) (*refreshed)[path].emplace(canonical_digest, digest);
            continue;
        }
        digests.emplace(name, digest);
    }
    if (raw_text) *raw_text = std::move(text);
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
// the folder the list names, which differs while the folder waits for its removal. A folder that waits after a
// delete that stopped early has lost files, and `whole` false accepts that, but nothing else.
Leftover check_leftover(const fs::path& root, const fs::path& workspace, const fs::path& at,
                        const fs::path& listed_at, const std::map<std::string, std::string>& listed, bool whole = true) {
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
    if (ec || (whole && found != listed.size())) return Leftover::changed;
    for (const auto& [name, digest] : listed) {
        std::string actual;
        const auto file = workspace / at / utf8_path(name).lexically_relative(listed_at);
        std::error_code exists_error;
        if (!whole && fs::symlink_status(root / file, exists_error).type() == fs::file_type::not_found) continue;
        if (file_digest(root, workspace / at / utf8_path(name).lexically_relative(listed_at), actual) || actual != digest)
            return Leftover::changed;
    }
    return Leftover::unchanged;
}

// Removes instruments/.staging when nothing waits in it, so that an update never leaves the folder behind. A folder that
// is not empty, a link, or a missing folder stays as it is.
void drop_empty_staging(const fs::path& root, const fs::path& workspace) {
    caliper_workspace::remove_empty_directory(root, workspace / "instruments" / ".staging");
}

fs::path waiting_folder(const std::string& id) { return fs::path("instruments") / ".staging" / (kRemovalPrefix + id); }


// Deletes the instrument folder that waits in the staging folder, but only the listed files that still have their
// listed digest. It follows the pattern of a package manager that removes a configuration file: compare with the
// recorded digest, move the unmodified item aside, delete it only at the end, and keep a modified item. A folder
// with any other content moves back to instruments/ and stays. Every step goes through the pinned helpers, so
// that a link in the path cannot redirect it.
Settle settle_staged(const fs::path& root, const fs::path& workspace, const std::string& id,
                     const std::map<std::string, std::string>& listed, std::error_code& error) {
    using namespace caliper_workspace;
    const auto folder = fs::path("instruments") / utf8_path(id);
    const auto waiting = waiting_folder(id);
    if (!staged_unchanged(root, workspace, id, listed)) {
        error = move_directory(root, workspace / waiting, workspace / folder);
        return error ? Settle::stuck : Settle::returned;
    }
    return delete_staged(root, workspace, id, listed, error);
}

// Moves a folder that passed its check out of the instrument scan with one rename, and then settles it. The
// check runs again on the renamed folder, because a person can edit the folder between the first check and the
// rename.
Settle remove_unchanged(const fs::path& root, const fs::path& workspace, const std::string& id,
                        const std::map<std::string, std::string>& listed, std::error_code& error) {
    using namespace caliper_workspace;
    if ((error = ensure_directory(root, workspace / "instruments" / ".staging"))) return Settle::stuck;
    if ((error = move_directory(root, workspace / "instruments" / utf8_path(id), workspace / waiting_folder(id))))
        return Settle::stuck;
    return settle_staged(root, workspace, id, listed, error);
}

struct StagedOutcome {
    Settle result;
    std::map<std::string, std::string> listed;
    std::error_code error;
};

// Resolves every folder that waits in the staging folder, so that none stays behind. A folder with listed files
// that still match their digests is deleted, even if instruments/<id> exists again, because it is only a copy of
// bundled files. Any other folder, and a folder that the list does not name, moves back to instruments/<id> as
// the person's instrument. If instruments/<id> exists already, a folder that is not a copy stays whole in staging,
// because nothing may be overwritten and nothing may be lost.
std::map<std::string, StagedOutcome> resolve_staging(const fs::path& root, const fs::path& workspace,
                                                     const std::map<std::string, std::string>& previous) {
    std::map<std::string, StagedOutcome> outcomes;
    std::vector<std::string> ids;
    std::error_code ec;
    const std::string prefix = kRemovalPrefix;
    for (fs::directory_iterator it(root / workspace / "instruments" / ".staging", ec), end; !ec && it != end;
         it.increment(ec)) {
        const auto name = it->path().filename().string();
        std::error_code entry_ec;
        if (name.compare(0, prefix.size(), prefix) != 0 || !fs::is_directory(it->symlink_status(entry_ec))) continue;
        const auto id = name.substr(prefix.size());
        if (instrument_id(fs::path("instruments") / utf8_path(id)) == id) ids.push_back(id);
    }
    for (const auto& id : ids) {
        StagedOutcome outcome{Settle::stuck, {}, {}};
        const auto folder = "instruments/" + id + "/";
        for (const auto& [name, digest] : previous)
            if (name.compare(0, folder.size(), folder) == 0) outcome.listed.emplace(name, digest);
        if (outcome.listed.empty()) {
            outcome.error = caliper_workspace::move_directory(root, workspace / waiting_folder(id),
                                                              workspace / "instruments" / utf8_path(id));
            outcome.result = outcome.error ? Settle::stuck : Settle::returned;
        } else {
            outcome.result = settle_staged(root, workspace, id, outcome.listed, outcome.error);
        }
        outcomes.emplace(id, std::move(outcome));
    }
    return outcomes;
}
}  // namespace

bool staged_unchanged(const fs::path& root, const fs::path& workspace, const std::string& id,
                      const std::map<std::string, std::string>& listed) {
    return check_leftover(root, workspace, waiting_folder(id), fs::path("instruments") / utf8_path(id), listed, false) ==
           Leftover::unchanged;
}

Settle delete_staged(const fs::path& root, const fs::path& workspace, const std::string& id,
                     const std::map<std::string, std::string>& listed, std::error_code& error) {
    using namespace caliper_workspace;
    const auto folder = fs::path("instruments") / utf8_path(id);
    const auto waiting = waiting_folder(id);
    std::vector<fs::path> file_paths, directory_paths;  // relative to the staged folder
    const auto top = root / workspace / waiting;
    for (fs::recursive_directory_iterator it(top, fs::directory_options::none, error), end; !error && it != end;
         it.increment(error)) {
        std::error_code type_error;
        const auto type = it->symlink_status(type_error).type();
        if (type_error) {
            error = type_error;
            break;
        }
        (type == fs::file_type::directory ? directory_paths : file_paths).push_back(it->path().lexically_relative(top));
    }
    if (error) return Settle::partial;
    // Only the listed names and the system files of a file browser go, and a listed file goes only if it still has
    // its listed digest. Whatever else is there, because it came after the check, stays.
    for (const auto& file : file_paths) {
        const auto name = relative_name(folder / file);
        const auto entry = listed.find(name);
        if (entry == listed.end() && !system_file(file.filename())) continue;
        if (entry != listed.end()) {
            std::string actual;
            if (file_digest(root, workspace / waiting / file, actual) || actual != entry->second) continue;
        }
        error = remove_regular(root, workspace / waiting / file);
        if (error == std::errc::no_such_file_or_directory || error == std::errc::invalid_argument) {
            error.clear();  // gone already, or no longer a regular file: it stays
            continue;
        }
        if (error) return Settle::partial;
    }
    std::sort(directory_paths.begin(), directory_paths.end(), [](const fs::path& a, const fs::path& b) {
        return std::distance(a.begin(), a.end()) > std::distance(b.begin(), b.end());
    });
    for (const auto& directory : directory_paths) {
        error = remove_empty_directory(root, workspace / waiting / directory);
        if (error == std::errc::directory_not_empty || error == std::errc::no_such_file_or_directory) error.clear();
        else if (error) return Settle::partial;
    }
    error = remove_empty_directory(root, workspace / waiting);
    if (!error) return Settle::done;
    if (error != std::errc::directory_not_empty) return Settle::partial;
    // Something that is not a copy of a bundled file is left in the folder: it is the person's.
    error = move_directory(root, workspace / waiting, workspace / folder);
    return error ? Settle::stuck : Settle::returned;
}


bool has_staged_removals(const fs::path& root, const fs::path& workspace) {
    std::error_code ec;
    const std::string prefix = kRemovalPrefix;
    for (fs::directory_iterator it(root / workspace / "instruments" / ".staging", ec), end; !ec && it != end;
         it.increment(ec))
        if (it->path().filename().string().compare(0, prefix.size(), prefix) == 0) return true;
    return false;
}

void resolve_demo_removals(const fs::path& root, const fs::path& workspace, const DemoFileNote& on_note) {
    if (!has_staged_removals(root, workspace)) return;
    // No wait for the lock: a busy workspace is skipped, and the next start or publish tries again.
    std::error_code ec;
    caliper_workspace::WorkspaceLock lock(root, ec, workspace, false);
    if (ec) return;
    struct StagingGuard {
        const fs::path& root;
        const fs::path& workspace;
        ~StagingGuard() { drop_empty_staging(root, workspace); }
    } staging_guard{root, workspace};
    std::map<std::string, std::string> previous;
    std::set<std::string> removed;
    if (previous_digests(root, workspace, previous, removed)) previous.clear();
    for (const auto& [id, outcome] : resolve_staging(root, workspace, previous)) {
        const auto folder = "instruments/" + id;
        if (!on_note) continue;
        switch (outcome.result) {
            case Settle::done: on_note("demo instrument deleted", folder); break;
            case Settle::returned: on_note("demo instrument kept", folder); break;
            case Settle::partial: on_note("demo delete incomplete", folder + ": " + outcome.error.message()); break;
            case Settle::stuck: on_note("demo delete failed", folder + ": " + outcome.error.message()); break;
        }
    }
}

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
    // Whatever way this update ends, no empty staging folder stays behind in instruments/.
    struct StagingGuard {
        const fs::path& root;
        const fs::path& workspace;
        ~StagingGuard() { drop_empty_staging(root, workspace); }
    } staging_guard{demos_root, workspace};
    std::map<std::string, std::string> previous;
    std::set<std::string> removed;
    BlueprintRefreshes refreshed;
    std::string existing_list_text;
    const auto list_error =
        previous_digests(demos_root, workspace, previous, removed, &refreshed, &existing_list_text);
    const bool missing_list = list_error == std::errc::no_such_file_or_directory;
    if (list_error && !missing_list) return fail(kBundledFiles, list_error);
    bool have_existing_list = !missing_list;
    // Folders that wait in staging from an update that stopped are resolved first, at every publish, before
    // any file is copied, so that a copy cannot take the place that a folder moves back to.
    const auto staged = resolve_staging(demos_root, workspace, previous);
    std::set<fs::path> skipped, groups;
    std::map<std::string, std::string> existing_digests, bundled_digests;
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
        const auto name = relative_name(rel);
        existing_digests[name] = digest;
        const auto old = previous.find(name);
        if (old != previous.end() && digest == old->second) continue;
        // A file that holds the bundled bytes already is left from an update that stopped before its list.
        std::string bundled;
        if (auto source_error = file_digest(source, rel, bundled)) return fail(rel, source_error);
        const bool same_as_bundled = (digest == bundled);
        bundled_digests[name] = std::move(bundled);
        if (!same_as_bundled) skipped.insert(ownership_path(rel));
    }
    if (on_skip)
        for (const auto& path : skipped) on_skip(relative_name(path));
    for (const auto& folder : folders) {
        if (skipped.count(ownership_path(folder))) continue;
        if (auto error = ensure_directory(demos_root, workspace / folder)) return fail(folder, error);
    }
    std::vector<caliper_net::Json::Member> entries;
    for (const auto& rel : files) {
        const auto group = ownership_path(rel);
        if (skipped.count(group)) continue;
        const auto name = relative_name(rel);
        if (const auto existing = existing_digests.find(name); existing != existing_digests.end()) {
            std::string source_digest;
            if (const auto cached = bundled_digests.find(name); cached != bundled_digests.end()) {
                source_digest = cached->second;
            } else if (auto source_error = file_digest(source, rel, source_digest)) {
                return fail(rel, source_error);
            }
            if (existing->second == source_digest) {
                entries.emplace_back(name, std::move(source_digest));
                continue;
            }
        }
#if CALIPER_HOST_BLUEPRINT_RUNTIME
        namespace bp = caliper_builder::blueprint;
        std::string old_text;
        const auto old = previous.find(name);
        const bool checked_old = old != previous.end() && rel.parent_path() == group && !instrument_id(group).empty() &&
                                 !read_regular(demos_root, workspace / rel, bp::limits::kTextBytes, old_text) &&
                                 sha256_hex(old_text.data(), old_text.size()) == old->second;
#endif
        std::string digest;
        ec = copy_regular(source, rel, demos_root, workspace / rel, [&](FILE* in, FILE* out, std::uintmax_t size) {
            digest = copy_and_hash_file(in, out, size);
            return !digest.empty();
        });
        if (ec) return fail(rel, ec);
#if CALIPER_HOST_BLUEPRINT_RUNTIME
        if (checked_old && digest != old->second) {
            const auto parsed = bp::parse_toml(old_text);
            if (parsed.ok()) {
                const auto canonical = bp::to_toml(parsed.blueprint);
                auto& versions = refreshed[name];
                // Keep proof for a checkpoint that skips a bundle revision. Each link requires the prior raw bytes.
                for (auto& version : versions)
                    if (version.second == old->second) version.second = digest;
                versions[sha256_hex(canonical.data(), canonical.size())] = digest;
            }
        }
#endif
        entries.emplace_back(name, std::move(digest));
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
        const bool again = instrument_id(fs::path("instruments") / utf8_path(*it)) != *it ||
                           fs::symlink_status(demos_root / workspace / "instruments" / utf8_path(*it), folder_error).type() !=
                               fs::file_type::not_found ||
                           std::any_of(groups.begin(), groups.end(), [&](const fs::path& group) { return instrument_id(group) == *it; });
        it = again ? removed.erase(it) : std::next(it);
    }
    auto write_list = [&](std::vector<caliper_net::Json::Member> members) {
        for (const auto& id : removed) members.emplace_back(kRemovedPrefix + id, sha256_hex(id.data(), id.size()));
        const auto stock_count = members.size();
        for (std::size_t i = 0; i < stock_count; ++i) {
            const auto name = members[i].first;
            const auto versions = refreshed.find(name);
            if (versions == refreshed.end()) continue;
            const auto digest = members[i].second.as_string();
            for (const auto& [saved, current] : versions->second)
                if (current == digest) members.emplace_back(kRefreshedPrefix + saved + "/" + name, current);
        }
        auto text = caliper_net::Json::object_of(members).dump() + "\n";
        if (text.size() > kBundledFilesBytes && members.size() > stock_count) {
            members.resize(stock_count);
            text = caliper_net::Json::object_of(std::move(members)).dump() + "\n";
        }
        if (text.size() > kBundledFilesBytes) return std::make_error_code(std::errc::file_too_large);
        if (have_existing_list && text == existing_list_text) return std::error_code{};
        auto write_ec = write_regular(demos_root, workspace / kBundledFiles, text);
        if (!write_ec) {
            existing_list_text = std::move(text);
            have_existing_list = true;
        }
        return write_ec;
    };
    const auto old_removed = removed;
    auto apply = [&](const std::string& id, Settle result, const std::map<std::string, std::string>& listed,
                     const std::error_code& settle_error) {
        const auto folder = fs::path("instruments") / utf8_path(id);
        switch (result) {
            case Settle::done:
                removed.insert(id);
                note("demo instrument deleted", relative_name(folder));
                break;
            case Settle::partial:
                removed.insert(id);
                note("demo delete incomplete", relative_name(folder) + ": " + settle_error.message());
                for (const auto& [name, digest] : listed) entries.emplace_back(name, digest);
                break;
            case Settle::returned:
                removed.erase(id);
                note("demo instrument kept", relative_name(folder));
                break;
            case Settle::stuck:
                if (!old_removed.count(id)) removed.erase(id);
                note("demo delete failed", relative_name(folder) + ": " + settle_error.message());
                for (const auto& [name, digest] : listed) entries.emplace_back(name, digest);
                break;
        }
    };
    std::set<std::string> resolved;
    for (const auto& [id, outcome] : staged) {
        apply(id, outcome.result, outcome.listed, outcome.error);
        resolved.insert(id);
    }
    // First pass: find the folders that are certainly unchanged.
    std::map<std::string, std::map<std::string, std::string>> unchanged;
    for (const auto& [id, listed] : leaving) {
        if (resolved.count(id)) continue;
        const auto folder = fs::path("instruments") / utf8_path(id);
        const auto state = check_leftover(demos_root, workspace, folder, folder, listed);
        if (state == Leftover::gone) continue;  // deleted by an earlier update or by the person
        if (state == Leftover::changed) {
            note("demo instrument kept", relative_name(folder));
            continue;
        }
        unchanged.emplace(id, listed);
    }
    // The list names the ids and keeps every entry before any delete starts, so that an update that stops
    // after a rename still tells a saved session about the deletion, and still has the digests to check with.
    if (!unchanged.empty()) {
        auto before = entries;
        for (const auto& [id, listed] : leaving)
            for (const auto& [name, digest] : listed) before.emplace_back(name, digest);
        for (const auto& item : unchanged) removed.insert(item.first);
        if (auto list_ec = write_list(std::move(before))) return fail(kBundledFiles, list_ec);
    }
    // Second pass: delete them. The entries of an instrument stay in the list until its delete has finished.
    for (const auto& [id, listed] : unchanged) {
        std::error_code settle_error;
        const auto result = remove_unchanged(demos_root, workspace, id, listed, settle_error);
        apply(id, result, listed, settle_error);
    }
    ec = write_list(std::move(entries));
    return !ec || fail(kBundledFiles, ec);
}

}  // namespace caliper_host
