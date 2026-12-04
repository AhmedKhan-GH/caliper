#include "caliper_codes.gen.h"
#include "instrument_files.h"
#include "../workspace_files.h"

#include <cstdio>
#include <fstream>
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

Error read_workspace_file(const fs::path& workspace, const fs::path& path, std::size_t limit,
                          std::string& text, const char* size_code) {
    const auto ec = caliper_workspace::read_regular(workspace, path.lexically_relative(workspace), limit, text);
    if (ec == std::errc::file_too_large) return Error(size_code, "The file exceeds its size limit.", path.u8string());
    if (ec) return Error(caliper_codes::kSessionIo, "The workspace file could not be read.", path.u8string());
    return {};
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
    if (Error e = read_workspace_file(workspace, path, caliper_workspace::kBundledFilesBytes, text, caliper_codes::kSessionTooLarge)) return e;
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

static Error read_pair(const fs::path& workspace, const fs::path& folder, const std::string& id, SavedInstrument& out) {
    std::error_code ec;
    if (!fs::is_directory(fs::symlink_status(folder, ec)))
        return Error(caliper_codes::kInstrumentNotFound, "The workspace has no instrument folder for " + id + ".", id);
    const auto manifest = folder / (id + ".caliper.toml");
    if (!fs::is_regular_file(fs::symlink_status(manifest, ec)))
        return Error(caliper_codes::kInstrumentNotFound, "The workspace has no regular instrument manifest for " + id + ".", id);
    out.id = id;
    if (Error e = read_workspace_file(workspace, manifest, kMaxManifestBytes, out.manifest, caliper_codes::kSessionTooLarge)) return e;
    auto info = manifest_info(out.manifest, manifest.u8string());
    if (info.error) return info.error;
    if (info.kind != "blueprint" || !plain_file_name(info.blueprint) || info.blueprint == manifest.filename())
        return Error(caliper_codes::kInstrumentNotBlueprint, "The manifest must name a blueprint in the instrument folder.", id);
    out.manifest_id = info.id;
    out.blueprint_name = info.blueprint;
    const auto file = folder / fs::u8path(info.blueprint);
    if (!fs::is_regular_file(fs::symlink_status(file, ec)))
        return Error(caliper_codes::kBlueprintNotFound, "The instrument has no regular blueprint file.", id);
    return read_workspace_file(workspace, file, blueprint::limits::kTextBytes, out.blueprint, caliper_codes::kBlueprintTooLarge);
}

Error read_instrument_files(const fs::path& workspace, const std::string& id, SavedInstrument& out) {
    if (Error e = check_instrument_folder(workspace, id)) return e;
    return read_pair(workspace, workspace / "instruments" / id, id, out);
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

static Error write_pair(const fs::path& folder, const SavedInstrument& files) {
    if (Error e = write_file_atomic((folder / (files.id + ".caliper.toml")).u8string(), files.manifest)) return e;
    return write_file_atomic((folder / fs::u8path(files.blueprint_name)).u8string(), files.blueprint);
}

// Check the folder after its rename into staging. Only the two recorded files may be discarded.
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

namespace {

constexpr char kInstrumentChange[] = ".caliper-instrument-change";

Error transaction_error(const std::error_code& ec) {
    return Error(caliper_codes::kInstrumentWriteFailed, "The saved instrument change could not finish: " + ec.message());
}

// Remove the commit marker last. A process that finds it must only finish cleanup.
Error finish_change(const fs::path& txn) {
    std::error_code ec;
    fs::remove_all(txn / "old", ec);
    if (!ec) fs::remove_all(txn / "new", ec);
    if (!ec) fs::remove(txn / "record", ec);
    if (!ec) fs::remove(txn / "committed", ec);
    if (!ec) fs::remove(txn, ec);
    return ec ? transaction_error(ec) : Error{};
}

Error commit_change(const fs::path& txn) {
    std::error_code ec;
    caliper_workspace::rename_exclusive(txn / "intent.json", txn / "committed", ec);
    return ec ? transaction_error(ec) : finish_change(txn);
}

}  // namespace

Error recover_instrument_change(const fs::path& workspace) {
    const auto root = workspace / "instruments";
    const auto txn = root / kInstrumentChange;
    std::error_code ec;
    const auto status = fs::symlink_status(txn, ec);
    if (status.type() == fs::file_type::not_found) return {};
    if (ec || !fs::is_directory(status)) return Error(caliper_codes::kInstrumentWriteFailed, "Invalid instrument transaction.");
    const auto committed = fs::symlink_status(txn / "committed", ec);
    if (fs::is_regular_file(committed)) return finish_change(txn);
    if (committed.type() != fs::file_type::not_found)
        return Error(caliper_codes::kInstrumentWriteFailed, "Invalid instrument commit marker.");
    const auto recorded = fs::symlink_status(txn / "intent.json", ec);
    if (recorded.type() == fs::file_type::not_found) {
        // Only staging writes can precede the closed intent file. A missing intent
        // with an original present is ambiguous. Preserve it for recovery.
        const auto old = fs::symlink_status(txn / "old", ec);
        if (old.type() != fs::file_type::not_found)
            return Error(caliper_codes::kInstrumentWriteFailed, "The original has no instrument transaction record.");
        return finish_change(txn);
    }
    std::string text;
    if (Error e = read_workspace_file(workspace, txn / "intent.json", kMaxManifestBytes, text, caliper_codes::kSessionTooLarge)) return e;
    const auto intent = nlohmann::json::parse(text, nullptr, false);
    if (!intent.is_object() || !intent.contains("source") || !intent["source"].is_string() ||
        !intent.contains("target") || !intent["target"].is_string())
        return Error(caliper_codes::kInstrumentWriteFailed, "Invalid instrument transaction record.");
    const auto source = intent["source"].get<std::string>();
    const auto target = intent["target"].get<std::string>();
    if ((!source.empty() && !valid_id(source)) || (!target.empty() && !valid_id(target)) ||
        (source.empty() && target.empty()))
        return Error(caliper_codes::kInstrumentWriteFailed, "Invalid instrument transaction ID.");
    const auto old = fs::symlink_status(txn / "old", ec);
    if (ec && old.type() != fs::file_type::not_found) return transaction_error(ec);
    const auto next = fs::symlink_status(txn / "new", ec);
    if (ec && next.type() != fs::file_type::not_found) return transaction_error(ec);
    ec.clear();
    if (fs::exists(old)) {
        if (source.empty() || !fs::is_directory(old)) return Error(caliper_codes::kInstrumentWriteFailed, "Invalid original instrument folder.");
        // Publication consumes new. A remove commits only when its transaction retires.
        bool restore = target.empty() || fs::exists(next);
        if (!restore) {
            const auto published = fs::symlink_status(root / target, ec);
            restore = published.type() == fs::file_type::not_found;
            if (!restore && (ec || !fs::is_directory(published)))
                return Error(caliper_codes::kInstrumentWriteFailed, "The published destination cannot be verified.", target);
        }
        if (restore) {
            caliper_workspace::rename_exclusive(txn / "old", root / source, ec);
            if (ec) return transaction_error(ec);
        }
    }
    return commit_change(txn);
}

Error change_instrument_files(const fs::path& workspace, const SavedInstrument* before,
                              const SavedInstrument* after, bool history) {
    const fs::path root = workspace / "instruments";
    const Error conflict(caliper_codes::kHistoryConflict, "The saved instrument changed after this step.");
    std::error_code ec;
    caliper_workspace::WorkspaceLock workspace_lock(workspace, ec);
    if (!ec) caliper_workspace::recover_demo_refresh(workspace, ec);
    if (ec) return transaction_error(ec);
    if (Error e = check_instrument_folder(workspace, "")) return e;
    if (Error e = recover_instrument_change(workspace)) return e;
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

    const auto txn = root / kInstrumentChange;
    if (!fs::create_directory(txn, ec))
        return transaction_error(ec ? ec : std::make_error_code(std::errc::file_exists));
    if (after) {
        if (Error e = write_pair(txn / "new", *after)) return e;
    }
    const nlohmann::json intent = {{"source", before ? before->id : ""}, {"target", after ? after->id : ""}};
    // No live path moves until a complete intent is visible. Recovery can discard its
    // temporary file if the process exits during preparation.
    const auto record = txn / "record";
    {
        std::ofstream output(record, std::ios::binary);
        output << intent.dump();
        output.close();
        if (!output) return Error(caliper_codes::kInstrumentWriteFailed, "The instrument transaction could not be recorded.");
    }
    caliper_workspace::rename_exclusive(record, txn / "intent.json", ec);
    if (ec) return transaction_error(ec);
    Error error;
    if (before) {
        caliper_workspace::rename_exclusive(root / before->id, txn / "old", ec);
        if (ec) error = history ? conflict : transaction_error(ec);
        else error = check_previous(workspace, txn / "old", *before, history);
    }
    if (!error && after) {
        caliper_workspace::rename_exclusive(txn / "new", root / after->id, ec);
        if (ec == std::errc::file_exists)
            error = history ? conflict : Error(caliper_codes::kInstrumentExists, "The destination ID is already in use.", after->id);
        else if (ec) error = transaction_error(ec);
    }
    if (error) {
        if (Error recovery = recover_instrument_change(workspace)) return recovery;
        return error;
    }
    // Publication commits a copy or rename. A remove commits at the marker.
    // Once committed, a cleanup failure leaves a journal for the next open.
    caliper_workspace::rename_exclusive(txn / "intent.json", txn / "committed", ec);
    if (ec && !after) {
        const Error mark_error = transaction_error(ec);
        if (Error recovery = recover_instrument_change(workspace)) return recovery;
        return mark_error;
    }
    if (!ec) finish_change(txn);
    return {};
}

}  // namespace caliper_builder::session_detail
