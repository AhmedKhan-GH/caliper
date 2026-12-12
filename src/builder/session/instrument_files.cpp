#include "../load_log.h"
#include "caliper_codes.gen.h"
#include "instrument_files.h"
#include "../workspace_files.h"
#include "../blueprint/internal.h"

#include <cctype>
#include <cstdio>
#include <string_view>
#include <fstream>
#include <sstream>

#include <caliper_builder/commands/sha256.h>
#include <caliper_builder/session/blueprint_edit.h>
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

ManifestInfo manifest_info(const std::string& text, const std::string& path) {
    ManifestInfo out;
    toml::table table;
    caliper_load::Span span{"instrument.parse", "manifest"};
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

Error read_workspace_file(const fs::path& workspace, const fs::path& path, std::size_t limit,
                          std::string& text, const char* size_code) {
    caliper_load::Span span{"instrument.read", "workspace file"};
    const auto ec = caliper_workspace::read_regular(workspace, path.lexically_relative(workspace), limit, text);
    if (ec == std::errc::file_too_large) return Error(size_code, "The file exceeds its size limit.", path.u8string());
    if (ec) return Error(caliper_codes::kSessionIo, "The workspace file could not be read.", path.u8string());
    return {};
}

static Error read_instrument_text(const fs::path& workspace, const fs::path& path, std::size_t limit,
                                  std::string& text, const char* size_code) {
    if (Error e = read_workspace_file(workspace, path, limit, text, size_code)) return e;
    if (!blueprint::detail::valid_utf8(text))
        return Error(caliper_codes::kInstrumentInvalidUtf8, "The instrument file must contain valid UTF-8.", path.filename().u8string());
    return {};
}

Error read_save_target(const fs::path& workspace, const std::string& id, SaveTarget& target) {
    const auto folder = workspace / "instruments" / id;
    auto read = [&](const char* suffix, std::size_t limit, const char* size_code, std::optional<std::string>& text) -> Error {
        const auto path = folder / (id + suffix);
        std::error_code ec;
        if (fs::symlink_status(path, ec).type() == fs::file_type::not_found) {
            text.reset();
            return {};
        }
        return read_instrument_text(workspace, path, limit, text.emplace(), size_code);
    };
    if (Error e = read(".caliper.toml", kMaxManifestBytes, caliper_codes::kSessionTooLarge, target.manifest)) return e;
    return read(".blueprint.toml", blueprint::limits::kTextBytes, caliper_codes::kBlueprintTooLarge, target.blueprint);
}

std::string SaveTarget::digest(const std::string& id, std::uint64_t doc, const std::string& draft) const {
    // A missing file has no hash. Even an empty file has a full SHA-256 digest.
    auto hash = [](const std::optional<std::string>& file) { return file ? command_sha256_hex(*file) : "-"; };
    return command_sha256_hex(id + ":" + std::to_string(doc) + ":" + hash(manifest) + ":" +
                              hash(blueprint) + ":" + command_sha256_hex(draft));
}

ManifestInfo read_manifest(const fs::path& workspace, const fs::path& file) {
    const auto path = file.u8string();
    ManifestInfo out;
    std::string text;
    if (Error e = read_workspace_file(workspace, file, kMaxManifestBytes, text, caliper_codes::kInstrumentNotBlueprint)) {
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

std::string title_save_id(const std::string& title) {
    std::string id;
    bool dash = false;
    for (char c : title) {
        const char l = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if ((l >= 'a' && l <= 'z') || (l >= '0' && l <= '9')) {
            if (dash && !id.empty()) id += '-';
            dash = false;
            id += l;
        } else {
            dash = true;
        }
    }
    if (id.empty()) id = "dashboard";
    if (id[0] < 'a' || id[0] > 'z') id = "d-" + id;
    if (id.size() > 56) id.resize(56);
    while (!id.empty() && id.back() == '-') id.pop_back();
    if (id.empty()) id = "dashboard";
    return id;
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


static Error read_bundled_files(const fs::path& workspace, nlohmann::json& files) {
    const auto path = workspace / caliper_workspace::kBundledFiles;
    std::error_code ec;
    auto status = fs::symlink_status(path, ec);
    if (status.type() == fs::file_type::not_found) {
        files = nlohmann::json::object();
        return {};
    }
    const Error invalid(caliper_codes::kSessionIo, "The bundled file list cannot be read.", path.filename().string());
    if (ec || !fs::is_regular_file(status)) return invalid;
    std::string text;
    if (Error e = read_workspace_file(workspace, path, caliper_workspace::kBundledFilesBytes, text, caliper_codes::kSessionTooLarge)) return e;
    files = nlohmann::json::parse(text, nullptr, false);
    if (!files.is_object()) return invalid;
    for (const auto& item : files.items()) {
        const auto& name = item.key();
        const auto& digest = item.value();
        if (!digest.is_string() || !caliper_workspace::valid_bundled_file(name, digest.get_ref<const std::string&>()))
            return invalid;
    }
    return {};
}

Error bundled_instruments(const fs::path& workspace, std::set<std::string>& ids, std::set<std::string>* removed) {
    nlohmann::json files;
    if (Error error = read_bundled_files(workspace, files)) return error;
    for (const auto& item : files.items()) {
        const auto& name = item.key();
        const std::string_view prefix = caliper_workspace::kRemovedPrefix;
        if (name.compare(0, prefix.size(), prefix) == 0) {
            if (removed) removed->insert(name.substr(prefix.size()));
            continue;
        }
        const auto rel = fs::u8path(name);
        auto part = rel.begin();
        if (*part == "instruments" && ++part != rel.end()) ids.insert(part->u8string());
    }
    return {};
}

bool bundled_blueprint_refreshed(const fs::path& workspace, const std::string& path,
                                 const std::string& saved_text, const std::string& disk_digest) {
    nlohmann::json files;
    if (read_bundled_files(workspace, files)) return false;
    const auto proof = caliper_workspace::kRefreshedPrefix + command_sha256_hex(saved_text) + "/" + path;
    return files.value(path, std::string{}) == disk_digest && files.value(proof, std::string{}) == disk_digest;
}

Error check_instrument_folder(const fs::path& workspace, const std::string& id) {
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
    for (const auto suffix : {".caliper.toml", ".blueprint.toml"}) {
        std::error_code ec;
        const auto path = workspace / "instruments" / id / (id + suffix);
        if (touches_protected_file(path.u8string()))
            return Error(caliper_codes::kInstrumentWriteFailed, "The saved instrument file is protected.", id);
        const auto status = fs::symlink_status(path, ec);
        if (status.type() != fs::file_type::not_found && (ec || !fs::is_regular_file(status)))
            return Error(caliper_codes::kInstrumentWriteFailed, "The saved instrument needs regular files.", id);
    }
    if (touches_protected_file((workspace / "instruments" / id).u8string()))
        return Error(caliper_codes::kSessionProtectedFile, "The instrument folder contains a protected file.", id);
    return {};
}

Error parse_saved_manifest(SavedInstrument& out, const std::string& path) {
    auto info = manifest_info(out.manifest, path);
    if (info.error) return info.error;
    if (info.kind != "blueprint" || !plain_file_name(info.blueprint) || info.blueprint == out.id + ".caliper.toml")
        return Error(caliper_codes::kInstrumentNotBlueprint, "The manifest must name a blueprint in the instrument folder.", out.id);
    out.manifest_id = info.id;
    out.blueprint_name = info.blueprint;
    return {};
}

static Error read_pair(const fs::path& workspace, const fs::path& folder, const std::string& id, SavedInstrument& out) {
    std::error_code ec;
    if (!fs::is_directory(fs::symlink_status(folder, ec)))
        return Error(caliper_codes::kInstrumentNotFound, "The workspace has no instrument folder for " + id + ".", id);
    const auto manifest = folder / (id + ".caliper.toml");
    if (!fs::is_regular_file(fs::symlink_status(manifest, ec)))
        return Error(caliper_codes::kInstrumentNotFound, "The workspace has no regular instrument manifest for " + id + ".", id);
    out.id = id;
    if (Error e = read_instrument_text(workspace, manifest, kMaxManifestBytes, out.manifest, caliper_codes::kSessionTooLarge)) return e;
    if (Error e = parse_saved_manifest(out, manifest.u8string())) return e;
    const auto file = folder / fs::u8path(out.blueprint_name);
    if (!fs::is_regular_file(fs::symlink_status(file, ec)))
        return Error(caliper_codes::kBlueprintNotFound, "The instrument has no regular blueprint file.", id);
    return read_instrument_text(workspace, file, blueprint::limits::kTextBytes, out.blueprint, caliper_codes::kBlueprintTooLarge);
}

Error read_instrument_files(const fs::path& workspace, const std::string& id, SavedInstrument& out) {
    if (Error e = check_instrument_folder(workspace, id)) return e;
    return read_pair(workspace, workspace / "instruments" / id, id, out);
}

Error retarget_instrument(SavedInstrument& files, const std::string& id, bool copy,
                          const std::string& title) {
    toml::table table;
    if (Error e = parse_manifest(files.manifest, files.id, table)) return e;
    auto& instrument = *table["instrument"].as_table();
    files.id = id;
    files.blueprint_name = id + ".blueprint.toml";
    instrument.insert_or_assign("blueprint", files.blueprint_name);
    if (copy) {
        files.manifest_id = manifest_id_for(id);
        instrument.insert_or_assign("id", files.manifest_id);
        if (!title.empty()) {
            auto parsed = blueprint::parse_toml(files.blueprint);
            if (Error e = first_blueprint_error(parsed.diagnostics)) return e;
            blueprint::Blueprint named;
            named.instrument.title = title;
            if (Error e = first_blueprint_error(blueprint::validate(named).diagnostics)) return e;
            parsed.blueprint.instrument.title = title;
            files.blueprint = blueprint::to_toml(parsed.blueprint);
            if (files.blueprint.size() > blueprint::limits::kTextBytes)
                return Error(caliper_codes::kBlueprintTooLarge, "The named blueprint exceeds the size limit.", id);
            instrument.insert_or_assign("name", title);
        }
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
        const auto entry = it->symlink_status(ec);
        if (ec) break;
        if (fs::is_symlink(entry))
            return Error(caliper_codes::kInstrumentWriteFailed, "The instrument folder cannot be a symbolic link.", other);
        if (!fs::is_directory(entry)) continue;
        const auto manifest = it->path() / (other + ".caliper.toml");
        std::error_code ignored;
        const auto status = fs::symlink_status(manifest, ignored);
        if (status.type() == fs::file_type::not_found) continue;
        if (ignored || !fs::is_regular_file(status))
            return Error(caliper_codes::kInstrumentWriteFailed, "The workspace manifest must be a regular file.", other);
        const auto info = read_manifest(root.parent_path(), manifest);
        if (info.error.code == caliper_codes::kInstrumentNotFound) return info.error;
        if (info.id == manifest_id)
            return Error(caliper_codes::kInstrumentExists, "The instrument " + other + " already has the manifest id " + manifest_id + ".", argument);
    }
    if (ec) return Error(caliper_codes::kSessionIo, "The instrument folders could not be listed.");
    return {};
}

static Error check_previous(const fs::path& workspace, const fs::path& dir, const SavedInstrument& expected, bool history) {
    const Error conflict(caliper_codes::kHistoryConflict, "The saved instrument changed after this step.");
    SavedInstrument current;
    if (Error e = read_pair(workspace, dir, expected.id, current)) return history ? conflict : e;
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

static Error file_error(const std::error_code& ec) {
    return Error(caliper_codes::kInstrumentWriteFailed, "The saved instrument change could not finish: " + ec.message());
}

Error publish_instrument(const fs::path& workspace, const SavedInstrument& files, bool history) {
    fs::path stage;
    if (auto ec = caliper_workspace::make_stage(workspace, stage)) return file_error(ec);
    const auto payload = stage / caliper_workspace::kStageFiles;
    auto ec = caliper_workspace::write_regular(workspace, payload / (files.id + ".caliper.toml"), files.manifest);
    if (!ec) ec = caliper_workspace::write_regular(workspace, payload / fs::u8path(files.blueprint_name), files.blueprint);
    if (!ec) ec = caliper_workspace::move_directory(workspace, payload, fs::path("instruments") / files.id);
    caliper_workspace::discard_stage(workspace, stage);
    if (!ec) return {};
    if (ec == std::errc::file_exists)
        return Error(history ? caliper_codes::kHistoryConflict : caliper_codes::kInstrumentExists, "The destination ID is already in use.", files.id);
    return file_error(ec);
}

// The caller holds the workspace lock from its first source read through publication.
Error change_instrument_files(const fs::path& workspace, const SavedInstrument* before,
                              const SavedInstrument* after, bool history, bool& published) {
    published = false;
    const fs::path root = workspace / "instruments";
    const Error conflict(caliper_codes::kHistoryConflict, "The saved instrument changed after this step.");
    if (Error e = check_instrument_folder(workspace, "")) return e;
    if (before) {
        if (Error e = writable_instrument(workspace, before->id)) return e;
        if (Error e = check_previous(workspace, root / before->id, *before, history)) return e;
    }
    if (after) {
        if (Error e = writable_instrument(workspace, after->id)) return e;
        std::error_code ec;
        if (fs::symlink_status(root / after->id, ec).type() != fs::file_type::not_found)
            return history ? conflict : Error(caliper_codes::kInstrumentExists, "The destination ID is already in use.", after->id);
        if (Error e = check_manifest_id(root, after->manifest_id, before ? before->id : "", "args.id"))
            return history ? conflict : e;
        if (Error e = publish_instrument(workspace, *after, history)) return e;
        published = true;
    }
    if (before) {
        fs::path retired;
        if (auto ec = caliper_workspace::make_stage(workspace, retired)) return file_error(ec);
        auto ec = caliper_workspace::move_directory(workspace, fs::path("instruments") / before->id,
                                                   retired / caliper_workspace::kStageFiles);
        // Startup can finish cleanup after a process exit.
        caliper_workspace::discard_stage(workspace, retired);
        if (ec) return file_error(ec);
    }
    return {};
}

}  // namespace caliper_builder::session_detail
