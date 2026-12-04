#include "demo_files.h"

#include "../../builder/workspace_files.h"
#include "net/json.h"
#include "sha256.h"

#include <iterator>
#include <vector>

namespace caliper_host {

namespace fs = std::filesystem;

bool publish_demo_files(const fs::path& source, const fs::path& demos_root, const fs::path& workspace,
                        const std::set<fs::path>& files, const std::set<fs::path>& folders, std::string* error) {
    using namespace caliper_workspace;
    auto fail = [&](const fs::path& path, const std::error_code& ec) {
        if (error) *error = "cannot publish " + path.string() + " (symbolic links are refused): " + ec.message();
        return false;
    };
    if (auto ec = ensure_directory(demos_root, workspace)) return fail(workspace, ec);
    std::error_code ec;
    WorkspaceLock lock(demos_root, ec, workspace);
    if (ec) return fail(workspace, ec);
    for (const auto& folder : folders) {
        if (auto error = ensure_directory(demos_root, workspace / folder)) return fail(folder, error);
    }
    std::vector<caliper_net::Json::Member> entries;
    for (const auto& rel : files) {
        if (*rel.begin() == ".caliper-files.lock" || *rel.begin() == kBundledFiles ||
            (*rel.begin() == "instruments" && std::next(rel.begin()) != rel.end() && *std::next(rel.begin()) == ".staging"))
            return fail(rel, std::make_error_code(std::errc::invalid_argument));
        std::string digest;
        ec = copy_regular(source, rel, demos_root, workspace / rel, [&](FILE* in, FILE* out, std::uintmax_t size) {
            digest = copy_and_hash_file(in, out, size);
            return !digest.empty();
        });
        if (ec) return fail(rel, ec);
        const auto name = rel.generic_u8string();
        entries.emplace_back(std::string(name.begin(), name.end()), std::move(digest));
    }
    const auto text = caliper_net::Json::object_of(std::move(entries)).dump() + "\n";
    if (text.size() > kBundledFilesBytes) return fail(kBundledFiles, std::make_error_code(std::errc::file_too_large));
    ec = write_regular(demos_root, workspace / kBundledFiles, text);
    return !ec || fail(kBundledFiles, ec);
}

}  // namespace caliper_host
