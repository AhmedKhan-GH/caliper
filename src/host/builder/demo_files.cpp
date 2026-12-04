#include "demo_files.h"

#include "../../builder/workspace_files.h"
#include "net/json.h"
#include "sha256.h"

#include <iterator>
#include <map>
#include <vector>

namespace caliper_host {

namespace fs = std::filesystem;

namespace {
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
}  // namespace

bool publish_demo_files(const fs::path& source, const fs::path& demos_root, const fs::path& workspace,
                        const std::set<fs::path>& files, const std::set<fs::path>& folders, std::string* error,
                        const std::function<void(const std::string&)>& on_skip) {
    using namespace caliper_workspace;
    auto fail = [&](const fs::path& path, const std::error_code& ec) {
        if (error) *error = "cannot publish " + path.string() + " (symbolic links are refused): " + ec.message();
        return false;
    };
    if (auto ec = ensure_directory(demos_root, workspace)) return fail(workspace, ec);
    std::error_code ec;
    WorkspaceLock lock(demos_root, ec, workspace);
    if (ec) return fail(workspace, ec);
    std::map<std::string, std::string> previous;
    const auto list_error = previous_digests(demos_root, workspace, previous);
    const bool missing_list = list_error == std::errc::no_such_file_or_directory;
    if (list_error && !missing_list) return fail(kBundledFiles, list_error);
    std::set<fs::path> skipped;
    for (const auto& rel : files) {
        if (*rel.begin() == ".caliper-files.lock" || *rel.begin() == kBundledFiles ||
            (*rel.begin() == "instruments" && std::next(rel.begin()) != rel.end() && *std::next(rel.begin()) == ".staging"))
            return fail(rel, std::make_error_code(std::errc::invalid_argument));
        if (missing_list) continue;
        const auto old = previous.find(relative_name(rel));
        ec = read_regular(demos_root, workspace / rel, [&](FILE* in, std::uintmax_t size) -> std::error_code {
            if (old != previous.end()) {
                const auto digest = copy_and_hash_file(in, nullptr, size);
                if (digest.empty()) return std::make_error_code(std::errc::io_error);
                if (digest == old->second) return {};
            }
            skipped.insert(ownership_path(rel));
            return {};
        });
        if (ec && ec != std::errc::no_such_file_or_directory) return fail(rel, ec);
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
    const auto text = caliper_net::Json::object_of(std::move(entries)).dump() + "\n";
    if (text.size() > kBundledFilesBytes) return fail(kBundledFiles, std::make_error_code(std::errc::file_too_large));
    ec = write_regular(demos_root, workspace / kBundledFiles, text);
    return !ec || fail(kBundledFiles, ec);
}

}  // namespace caliper_host
