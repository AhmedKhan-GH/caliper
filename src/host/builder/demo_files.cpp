#include "demo_files.h"

#include "../../builder/workspace_files.h"
#include "host_version.h"
#include "net/json.h"
#include "sha256.h"

#include <chrono>
#include <ctime>
#include <iterator>
#include <map>
#include <vector>

namespace caliper_host {

namespace fs = std::filesystem;

namespace {
// An unchanged instrument that left the bundle moves here. The instrument scan reads only instruments/.
constexpr char kRetiredFolder[] = ".caliper-retired";
// A folder with more entries is not checked, and it stays where it is.
constexpr std::size_t kMaxRetiredEntries = 4096;
// Retired names are <id>, <id>.2, <id>.3 and so on. An instrument id never holds a dot.
constexpr int kMaxRetiredNames = 1000;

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
                                 std::map<std::string, std::string>& digests) {
    std::string text;
    auto ec = caliper_workspace::read_regular(root, workspace / caliper_workspace::kBundledFiles,
                                              caliper_workspace::kBundledFilesBytes, text);
    if (ec) return ec;
    caliper_net::Json list;
    if (!caliper_net::Json::parse(text.data(), text.size(), &list, nullptr) || !list.is_object())
        return std::make_error_code(std::errc::invalid_argument);
    for (const auto& [name, value] : list.members()) {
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
// An extra or missing file, a link or a different digest makes it the person's. A system file of the
// file browser is not an edit, and it moves with the folder.
Leftover check_leftover(const fs::path& root, const fs::path& workspace, const fs::path& folder,
                        const std::map<std::string, std::string>& listed) {
    const auto base = root / workspace;
    std::error_code ec;
    const auto status = fs::symlink_status(base / folder, ec);
    if (status.type() == fs::file_type::not_found) return Leftover::gone;
    if (ec || !fs::is_directory(status)) return Leftover::changed;
    std::set<std::string> parents;
    for (const auto& item : listed)
        for (auto parent = utf8_path(item.first).parent_path(); parent != folder && parent.has_relative_path();
             parent = parent.parent_path())
            parents.insert(relative_name(parent));
    std::size_t found = 0, seen = 0;
    for (fs::recursive_directory_iterator it(base / folder, fs::directory_options::none, ec), end;
         !ec && it != end; it.increment(ec)) {
        if (++seen > kMaxRetiredEntries) return Leftover::changed;
        std::error_code entry_ec;
        const auto entry = it->symlink_status(entry_ec);
        if (entry_ec) return Leftover::changed;
        const auto name = relative_name(it->path().lexically_relative(base));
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
        if (file_digest(root, workspace / utf8_path(name), actual) || actual != digest) return Leftover::changed;
    }
    return Leftover::unchanged;
}

std::string utc_now() {
    const auto now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm parts{};
#ifdef _WIN32
    gmtime_s(&parts, &now);
#else
    gmtime_r(&now, &parts);
#endif
    char text[32] = {};
    std::strftime(text, sizeof(text), "%Y-%m-%dT%H:%M:%SZ", &parts);
    return text;
}

// Moves an unchanged instrument folder to a free name in the retired folder, then writes its record beside it.
// A retired folder or record of the same name stays as it is. `recorded` is false when only the record failed.
std::error_code retire(const fs::path& root, const fs::path& workspace, const std::string& id,
                       const std::map<std::string, std::string>& listed, fs::path& retired, bool& recorded) {
    using namespace caliper_workspace;
    const auto place = workspace / kRetiredFolder / "instruments";
    if (auto ec = ensure_directory(root, place)) return ec;
    for (int n = 1; n <= kMaxRetiredNames; ++n) {
        const std::string name = n == 1 ? id : id + "." + std::to_string(n);
        const auto record = place / (name + ".json");
        std::error_code ec;
        if (fs::symlink_status(root / place / name, ec).type() != fs::file_type::not_found ||
            fs::symlink_status(root / record, ec).type() != fs::file_type::not_found)
            continue;
        ec = move_directory(root, workspace / "instruments" / utf8_path(id), place / name);
        if (ec == std::errc::file_exists || ec == std::errc::directory_not_empty) continue;
        if (ec) return ec;
        retired = place / name;
        std::vector<caliper_net::Json::Member> files;
        for (const auto& [file, digest] : listed) files.emplace_back(file, digest);
        std::vector<caliper_net::Json::Member> fields;
        fields.emplace_back("instrument", id);
        fields.emplace_back("from", "instruments/" + id);
        fields.emplace_back("retired_at", utc_now());
        fields.emplace_back("app_version", kHostVersionStr);
        fields.emplace_back("reason", "The bundled demo no longer has this instrument, and its files were unchanged.");
        fields.emplace_back("files", caliper_net::Json::object_of(std::move(files)));
        recorded = !write_regular(root, record, caliper_net::Json::object_of(std::move(fields)).dump() + "\n");
        return {};
    }
    return std::make_error_code(std::errc::file_exists);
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
    const auto list_error = previous_digests(demos_root, workspace, previous);
    const bool missing_list = list_error == std::errc::no_such_file_or_directory;
    if (list_error && !missing_list) return fail(kBundledFiles, list_error);
    std::set<fs::path> skipped, groups;
    for (const auto& rel : files) {
        if (*rel.begin() == ".caliper-files.lock" || *rel.begin() == kBundledFiles || *rel.begin() == kRetiredFolder ||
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
    for (const auto& [id, listed] : leaving) {
        const auto folder = fs::path("instruments") / utf8_path(id);
        const auto state = check_leftover(demos_root, workspace, folder, listed);
        if (state == Leftover::gone) continue;  // retired by an earlier update that stopped, or removed by the person
        if (state == Leftover::changed) {
            note("demo instrument kept", relative_name(folder));
            continue;
        }
        fs::path retired;
        bool recorded = false;
        if (const auto move_error = retire(demos_root, workspace, id, listed, retired, recorded)) {
            // The list keeps the entries, so that the next update tries again.
            note("demo retire failed", relative_name(folder) + ": " + move_error.message());
            for (const auto& [name, digest] : listed) entries.emplace_back(name, digest);
            continue;
        }
        note("demo instrument retired", relative_name(retired.lexically_relative(workspace)) +
                                            (recorded ? "" : " (its record could not be written)"));
    }
    const auto text = caliper_net::Json::object_of(std::move(entries)).dump() + "\n";
    if (text.size() > kBundledFilesBytes) return fail(kBundledFiles, std::make_error_code(std::errc::file_too_large));
    ec = write_regular(demos_root, workspace / kBundledFiles, text);
    return !ec || fail(kBundledFiles, ec);
}

}  // namespace caliper_host
