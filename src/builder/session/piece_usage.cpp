#include "piece_usage.h"

#include "instrument_files.h"
#include "util.h"

#include <caliper_builder/blueprint/format.h>
#include <caliper_builder/loaders/loader.h>

#include <filesystem>

namespace caliper_builder {

Error saved_piece_usage(const std::string& workspace, PieceUsage& usage) {
    namespace fs = std::filesystem;
    using namespace session_detail;
    const fs::path root = fs::u8path(workspace) / "instruments";
    std::error_code ec;
    auto status = [](const fs::path& path, std::error_code& ec) {
        auto st = fs::symlink_status(path, ec);
        if (ec == std::errc::no_such_file_or_directory) ec.clear();
        return st;
    };
    auto unreadable = [](const fs::path& path) {
        return Error(caliper_codes::kSessionIo, "Cannot check saved piece usage at " + path.filename().u8string() + ".");
    };
    auto read_instrument = [&](const fs::path& dir, const std::string& id) -> Error {
        std::error_code file_ec;
        const auto folder = status(dir, file_ec);
        if (file_ec || fs::is_symlink(folder)) return unreadable(dir);
        if (!fs::is_directory(folder)) return {};
        const auto manifest = dir / fs::u8path(id + ".caliper.toml");
        const auto file = status(manifest, file_ec);
        if (file_ec) return unreadable(manifest);
        if (!fs::exists(file)) return {};
        if (!fs::is_regular_file(file)) return unreadable(manifest);
        const ManifestInfo info = read_manifest(root.parent_path(), manifest);
        if (info.error) return info.error;
        if (info.kind != "blueprint") return {};
        if (!plain_file_name(info.blueprint)) return unreadable(manifest);
        const auto path = dir / fs::u8path(info.blueprint);
        if (!fs::is_regular_file(status(path, file_ec)) || file_ec) return unreadable(path);
        std::string text;
        if (Error e = read_workspace_file(root.parent_path(), path, blueprint::limits::kTextBytes, text,
                                          caliper_codes::kSessionTooLarge)) return e;
        const auto parsed = blueprint::parse_toml(text);
        if (!parsed.ok()) return Error(parsed.diagnostics.front().code, parsed.diagnostics.front().message);
        for (const auto& program : parsed.blueprint.programs) {
            const auto& pin = program.piece;
            if (pin && pin->from == blueprint::PieceFrom::workspace)
                usage[{pin->name, pin->version}].insert(id);
        }
        return {};
    };
    const auto st = status(root, ec);
    if (ec || fs::is_symlink(st)) return unreadable(root);
    if (!fs::exists(st)) return {};
    Error first_warning;
    std::size_t seen = 0;
    for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
        if (++seen > kMaxInstrumentFolders)
            return Error(caliper_codes::kSessionTooLarge, "Too many instrument folders to check saved piece usage.");
        const fs::path dir = it->path();
        const std::string id = dir.filename().u8string();
        if (!valid_id(id)) continue;
        if (Error e = read_instrument(dir, id); e && !first_warning)
            first_warning = Error(e.code, "Instrument " + id + ": " + e.message);
    }
    return ec ? unreadable(root) : first_warning;
}

}  // namespace caliper_builder
