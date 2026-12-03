#include "demo_files.h"

#include "../../builder/workspace_files.h"
#include "net/json.h"
#include "sha256.h"

#include <fstream>
#include <vector>

namespace caliper_host {

namespace fs = std::filesystem;

bool publish_demo_files(const fs::path& stage, const fs::path& workspace, std::string* error) {
    using namespace caliper_workspace;
    auto fail = [&](const std::string& reason) {
        if (error) *error = reason;
        return false;
    };
    std::vector<fs::path> files;
    std::vector<caliper_net::Json::Member> entries;
    std::error_code ec;
    for (fs::recursive_directory_iterator it(stage, ec), end; !ec && it != end; it.increment(ec)) {
        const fs::path rel = it->path().lexically_relative(stage);
        const fs::path dest = workspace / rel;
        const auto status = fs::symlink_status(dest, ec);
        if (status.type() == fs::file_type::not_found) ec.clear();
        if (fs::is_symlink(status)) return fail("refusing symbolic link: " + dest.string());
        if (ec) return fail("cannot replace demo path: " + dest.string());
        if (it->is_directory(ec)) {
            fs::create_directory(dest, ec);
            if (ec) return fail("cannot create demo folder: " + dest.string());
            continue;
        }
        if (fs::exists(status) && !fs::is_regular_file(status))
            return fail("expected a regular demo file: " + dest.string());
        const std::string digest = sha256_file(it->path());
        if (digest.empty()) return fail("cannot read demo file: " + rel.string());
        files.push_back(rel);
        const auto utf8 = rel.generic_u8string();
        entries.emplace_back(std::string(utf8.begin(), utf8.end()), digest);
    }
    if (ec) return fail("cannot inspect staged demo: " + ec.message());
    const std::string text = caliper_net::Json::object_of(std::move(entries)).dump() + "\n";
    if (text.size() > kBundledFilesBytes) return fail("the bundled file list exceeds its size limit");
    const auto index = workspace / kBundledFiles;
    const auto status = fs::symlink_status(index, ec);
    if (status.type() == fs::file_type::not_found) ec.clear();
    if (ec || (fs::exists(status) && !fs::is_regular_file(status)) || fs::exists(stage / kBundledFiles))
        return fail("invalid bundled file list path");
    std::ofstream out(stage / kBundledFiles, std::ios::binary);
    out << text;
    out.close();
    if (!out) return fail("cannot write the bundled file list");
    // Publish the protection before the first bundled file becomes visible.
    files.insert(files.begin(), kBundledFiles);
    for (const auto& rel : files) {
        const auto dest = workspace / rel;
#ifdef _WIN32
        if (fs::exists(dest, ec)) fs::permissions(dest, fs::perms::owner_write, fs::perm_options::add, ec);
#endif
        fs::rename(stage / rel, dest, ec);
        if (ec) return fail("cannot replace " + dest.string() + ": " + ec.message());
    }
    return true;
}

}  // namespace caliper_host
