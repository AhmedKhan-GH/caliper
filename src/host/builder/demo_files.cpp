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
    WorkspaceLock lock(workspace, ec);
    if (ec) return fail("cannot lock the demo workspace: " + ec.message());
    recover_demo_refresh(workspace, ec);
    if (ec) return fail("cannot restore the previous demo refresh: " + ec.message());
    for (fs::recursive_directory_iterator it(stage, ec), end; !ec && it != end; it.increment(ec)) {
        const fs::path rel = it->path().lexically_relative(stage);
        if (*rel.begin() == kDemoRefresh || *rel.begin() == ".caliper-files.lock" || *rel.begin() == kBundledFiles)
            return fail("reserved demo file path: " + rel.string());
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
    files.emplace_back(kBundledFiles);
    StagingDirectory backup(workspace, ec);
    if (ec) return fail("cannot create the demo backup: " + ec.message());
    const auto plan = backup.path / "plan";
    const auto journal = workspace / kDemoRefresh;
    fs::create_directories(plan / "old", ec);
    if (!ec) fs::create_directory(plan / "absent", ec);
    if (ec) return fail("cannot prepare the demo backup: " + ec.message());
    for (const auto& rel : files) {
        const auto dest = workspace / rel;
        const bool existed = fs::exists(dest, ec);
        if (ec) return fail("cannot inspect " + dest.string());
        const auto record = plan / (existed ? "old" : "absent") / rel;
        fs::create_directories(record.parent_path(), ec);
        if (ec) return fail("cannot prepare backup for " + rel.string());
        if (existed) {
            fs::copy_file(dest, record, ec);
            if (ec) return fail("cannot back up " + rel.string() + ": " + ec.message());
        } else {
            std::ofstream marker(record, std::ios::binary);
            marker.close();
            if (!marker) return fail("cannot record a new file: " + rel.string());
        }
    }
    // Renaming an incoming file into the workspace also records its publication.
    // A rollback leaves entries that never left incoming untouched.
    rename_exclusive(stage, plan / "incoming", ec);
    if (ec) return fail("cannot stage the demo files: " + ec.message());
    rename_exclusive(plan, journal, ec);
    if (ec) return fail("cannot publish the demo backup: " + ec.message());
    for (const auto& rel : files) {
        const auto dest = workspace / rel;
#ifdef _WIN32
        if (fs::exists(dest, ec)) fs::permissions(dest, fs::perms::owner_write, fs::perm_options::add, ec);
#endif
        if (!ec) fs::rename(journal / "incoming" / rel, dest, ec);
        if (ec) break;
    }
    if (!ec) rename_exclusive(journal, backup.path / "retired", ec);
    if (!ec) return true;
    const auto reason = ec.message();
    recover_demo_refresh(workspace, ec);
    return fail("cannot publish the demo: " + reason + (ec ? "; recovery: " + ec.message() : ""));
}

}  // namespace caliper_host
