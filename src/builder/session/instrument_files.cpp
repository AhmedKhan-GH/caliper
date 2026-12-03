#include "caliper_codes.gen.h"
#include "instrument_files.h"
#include "../workspace_files.h"

#include <cstdio>
#include <sstream>

#include <caliper_builder/blueprint/blueprint.h>
#include <caliper_builder/loaders/paths.h>
#include <caliper_builder/loaders/loader.h>


#include <toml++/toml.hpp>

#include "util.h"

namespace caliper_builder::session_detail {

namespace fs = std::filesystem;

static Error parse_manifest(const std::string& text, const std::string& path, toml::table& table) {
#if TOML_EXCEPTIONS
    try {
        table = toml::parse(text);
    } catch (const toml::parse_error& e) {
        return Error(caliper_codes::kInstrumentNotBlueprint, "The manifest is not valid TOML: " +
                     std::string(e.description()) + ".", path);
    }
#else
    auto parsed = toml::parse(text);
    if (!parsed) return Error(caliper_codes::kInstrumentNotBlueprint, "The manifest is not valid TOML.", path);
    table = std::move(parsed).table();
#endif
    return {};
}

static ManifestInfo manifest_info(const std::string& text, const std::string& path) {
    ManifestInfo out;
    toml::table table;
    out.error = parse_manifest(text, path, table);
    if (out.error) return out;
    const toml::table* instrument = table["instrument"].as_table();
    if (!instrument) {
        out.error = Error(caliper_codes::kInstrumentNotBlueprint, "The manifest has no [instrument] table.", path);
        return out;
    }
    auto text_of = [&](const char* key) { return (*instrument)[key].value<std::string>().value_or(std::string()); };
    out.id = text_of("id");
    out.name = text_of("name");
    out.version = text_of("version");
    out.kind = (*instrument)["kind"] ? text_of("kind") : std::string("library");
    out.blueprint = text_of("blueprint");
    return out;
}

ManifestInfo read_manifest(const std::string& path) {
    ManifestInfo out;
    std::string text;
    if (Error e = read_file_bounded(path, kMaxManifestBytes, &text, caliper_codes::kInstrumentNotBlueprint)) {
        out.error = e.code == caliper_codes::kSessionIo
                        ? Error(caliper_codes::kInstrumentNotFound, "The instrument's manifest could not be read.", path)
                        : e;
        return out;
    }
    return manifest_info(text, path);
}

std::string toml_quote(const std::string& text) {
    std::string out = "\"";
    for (unsigned char c : text) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20 || c == 0x7F) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04X", c);
                    out += buf;
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    return out + "\"";
}

std::string manifest_text(const std::string& manifest_id, const std::string& name, const std::string& version,
                          const std::optional<std::string>& summary, const std::string& blueprint_file) {
    std::string out = "[instrument]\n";
    out += "id = " + toml_quote(manifest_id) + "\n";
    out += "name = " + toml_quote(name) + "\n";
    out += "version = " + toml_quote(version) + "\n";
    if (summary) out += "summary = " + toml_quote(*summary) + "\n";
    out += "kind = \"blueprint\"\n";
    out += "blueprint = " + toml_quote(blueprint_file) + "\n";
    return out;
}

std::string manifest_id_for(const std::string& workspace_id) {
    std::string out = "local.";
    for (char c : workspace_id) out += c == '_' ? '-' : c;
    return out;
}

bool plain_file_name(const std::string& name) {
    if (name.empty() || name == "." || name == ".." || name.size() > 255) return false;
    for (unsigned char c : name)
        if (c == '/' || c == '\\' || c < 0x20 || c == 0x7F || c == ':') return false;
    return true;
}


Error bundled_instruments(const fs::path& workspace, std::set<std::string>& ids) {
    const auto path = workspace / caliper_workspace::kBundledFiles;
    std::error_code ec;
    auto status = fs::symlink_status(path, ec);
    if (status.type() == fs::file_type::not_found) return {};
    const Error invalid(caliper_codes::kSessionIo, "The bundled file list cannot be read.", path.filename().string());
    if (ec || !fs::is_regular_file(status)) return invalid;
    std::string text;
    if (Error e = read_file_bounded(path.u8string(), caliper_workspace::kBundledFilesBytes, &text)) return e;
    const auto files = nlohmann::json::parse(text, nullptr, false);
    if (!files.is_object()) return invalid;
    for (const auto& item : files.items()) {
        const auto& name = item.key();
        const auto& digest = item.value();
        if (!digest.is_string()) return invalid;
        const auto& hex = digest.get_ref<const std::string&>();
        if (hex.size() != 64 || hex.find_first_not_of("0123456789abcdef") != std::string::npos) return invalid;
        const auto rel = fs::u8path(name);
        if (name.empty() || rel.has_root_path() || name.find('\\') != std::string::npos) return invalid;
        for (const auto& part : rel)
            if (part == "." || part == ".." || part.empty()) return invalid;
        auto part = rel.begin();
        if (*part == "instruments" && ++part != rel.end()) ids.insert(part->u8string());
    }
    return {};
}

static Error check_instrument_folder(const fs::path& workspace, const std::string& id) {
    std::error_code ec;
    for (const auto& dir : {workspace / "instruments", workspace / "instruments" / id}) {
        const auto st = fs::symlink_status(dir, ec);
        if (st.type() == fs::file_type::not_found) continue;
        if (ec || !fs::is_directory(st))
            return Error(caliper_codes::kInstrumentWriteFailed, "The instrument needs a regular workspace folder.", id);
    }
    return {};
}

Error writable_instrument(const fs::path& workspace, const std::string& id) {
    std::set<std::string> originals;
    if (Error e = bundled_instruments(workspace, originals)) return e;
    if (originals.count(id))
        return Error(caliper_codes::kInstrumentReadOnly, "This instrument is a bundled original. Copy it to a new ID to change it.", id);
    if (Error e = check_instrument_folder(workspace, id)) return e;
    if (touches_protected_file((workspace / "instruments" / id).u8string()))
        return Error(caliper_codes::kSessionProtectedFile, "The instrument folder contains a protected file.", id);
    return {};
}

static Error read_pair(const fs::path& folder, const std::string& id, SavedInstrument& out) {
    std::error_code ec;
    if (!fs::is_directory(fs::symlink_status(folder, ec)))
        return Error(caliper_codes::kInstrumentNotFound, "The workspace has no instrument folder for " + id + ".", id);
    const auto manifest = folder / (id + ".caliper.toml");
    if (!fs::is_regular_file(fs::symlink_status(manifest, ec)))
        return Error(caliper_codes::kInstrumentNotFound, "The workspace has no regular instrument manifest for " + id + ".", id);
    out.id = id;
    if (Error e = read_file_bounded(manifest.u8string(), kMaxManifestBytes, &out.manifest)) return e;
    auto info = manifest_info(out.manifest, manifest.u8string());
    if (info.error) return info.error;
    if (info.kind != "blueprint" || !plain_file_name(info.blueprint) || info.blueprint == manifest.filename())
        return Error(caliper_codes::kInstrumentNotBlueprint, "The manifest must name a blueprint in the instrument folder.", id);
    out.manifest_id = info.id;
    out.blueprint_name = info.blueprint;
    const auto file = folder / fs::u8path(info.blueprint);
    if (!fs::is_regular_file(fs::symlink_status(file, ec)))
        return Error(caliper_codes::kBlueprintNotFound, "The instrument has no regular blueprint file.", id);
    return read_file_bounded(file.u8string(), blueprint::limits::kTextBytes, &out.blueprint, caliper_codes::kBlueprintTooLarge);
}

Error read_instrument_files(const fs::path& workspace, const std::string& id, SavedInstrument& out) {
    if (Error e = check_instrument_folder(workspace, id)) return e;
    return read_pair(workspace / "instruments" / id, id, out);
}

Error retarget_instrument(SavedInstrument& files, const std::string& id, bool copy) {
    toml::table table;
    if (Error e = parse_manifest(files.manifest, files.id, table)) return e;
    auto& instrument = *table["instrument"].as_table();
    files.id = id;
    files.blueprint_name = id + ".blueprint.toml";
    instrument.insert_or_assign("blueprint", files.blueprint_name);
    if (copy) {
        files.manifest_id = manifest_id_for(id);
        instrument.insert_or_assign("id", files.manifest_id);
    }
    std::ostringstream text;
    text << table << '\n';
    files.manifest = text.str();
    if (files.manifest.size() > kMaxManifestBytes)
        return Error(caliper_codes::kSessionTooLarge, "The new manifest exceeds the manifest size limit.", id);
    return {};
}

Error check_manifest_id(const fs::path& root, const std::string& manifest_id,
                        const std::string& except_id, const char* argument) {
    std::error_code ec;
    for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
        const std::string other = it->path().filename().u8string();
        if (other == except_id || !valid_id(other)) continue;
        const auto manifest = it->path() / (other + ".caliper.toml");
        std::error_code ignored;
        if (!fs::is_regular_file(manifest, ignored)) continue;
        if (read_manifest(manifest.u8string()).id == manifest_id)
            return Error(caliper_codes::kInstrumentExists, "The instrument " + other + " already has the manifest id " + manifest_id + ".", argument);
    }
    if (ec) return Error(caliper_codes::kSessionIo, "The instrument folders could not be listed.");
    return {};
}

static Error write_pair(const fs::path& folder, const SavedInstrument& files) {
    if (Error e = write_file_atomic((folder / (files.id + ".caliper.toml")).u8string(), files.manifest)) return e;
    return write_file_atomic((folder / fs::u8path(files.blueprint_name)).u8string(), files.blueprint);
}

// Check the folder after its rename into staging. Only the two recorded files may be discarded.
static Error check_previous(const fs::path& dir, const SavedInstrument& expected, bool history) {
    const Error conflict(caliper_codes::kHistoryConflict, "The saved instrument changed after this step.");
    SavedInstrument current;
    if (Error e = read_pair(dir, expected.id, current)) return history ? conflict : e;
    if (expected.manifest != current.manifest || expected.blueprint != current.blueprint) return conflict;
    std::error_code ec;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        const auto name = it->path().filename().u8string();
        if (name != expected.id + ".caliper.toml" && name != expected.blueprint_name)
            return Error(caliper_codes::kInstrumentWriteFailed, "The instrument folder contains extra files.", expected.id);
    }
    if (ec) return Error(caliper_codes::kSessionIo, "The instrument folder could not be read.", expected.id);
    return {};
}

Error change_instrument_files(const fs::path& workspace, const SavedInstrument* before,
                              const SavedInstrument* after, bool history) {
    const fs::path root = workspace / "instruments";
    const Error conflict(caliper_codes::kHistoryConflict, "The saved instrument changed after this step.");
    std::error_code ec;
    if (after) {
        if (Error e = writable_instrument(workspace, after->id)) return e;
        const auto status = fs::symlink_status(root / after->id, ec);
        if (status.type() != fs::file_type::not_found)
            return history ? conflict : Error(caliper_codes::kInstrumentExists, "The destination id is already in use.", after->id);
        if (Error e = check_manifest_id(root, after->manifest_id, before ? before->id : "", "args.id"))
            return history ? conflict : e;
    }
    if (before) {
        if (Error e = writable_instrument(workspace, before->id)) return e;
    }

    caliper_workspace::StagingDirectory stage(root, ec);
    if (ec) return Error(caliper_codes::kInstrumentWriteFailed, "The workspace cannot create a staging folder.");
    const auto next = stage.path / "new";
    const auto previous = stage.path / "old";
    if (after)
        if (Error e = write_pair(next, *after)) return e;
    Error error;
    if (before) {
        fs::rename(root / before->id, previous, ec);
        if (ec) return history ? conflict : Error(caliper_codes::kInstrumentWriteFailed, "The original folder could not be moved.", before->id);
        error = check_previous(previous, *before, history);
    }
    if (!error && after) {
        fs::rename(next, root / after->id, ec);
        if (ec) error = Error(caliper_codes::kInstrumentWriteFailed, "The new instrument folder could not be published.", after->id);
    }
    if (error && before) {
        fs::rename(previous, root / before->id, ec);
        if (ec) {
            stage.path.clear();  // Preserve the original if another writer occupied its folder.
            return Error(caliper_codes::kInstrumentWriteFailed, "The original files remain in the staging folder.", previous.u8string());
        }
    }
    return error;
}

}  // namespace caliper_builder::session_detail
