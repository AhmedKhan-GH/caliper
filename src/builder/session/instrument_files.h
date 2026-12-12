#pragma once
// The files of a saved instrument written as a blueprint (design/blueprint-format.md,
// The manifest of an instrument): instruments/<id>/<id>.caliper.toml and
// <id>.blueprint.toml. Not a public header.
#include <caliper_builder/error.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <set>
#include <optional>
#include <string>

namespace caliper_builder::session_detail {

inline constexpr std::size_t kMaxInstrumentFolders = 4096;
constexpr std::size_t kMaxManifestBytes = 64 * 1024;

struct ManifestInfo {
    Error error;
    std::string id;       // instrument.id
    std::string name;     // instrument.name
    std::string version;  // instrument.version
    std::string kind;     // instrument.kind; "library" when absent
    std::string blueprint;     // instrument.blueprint
};

// Reads the [instrument] table of a manifest. Other tables are not checked here.
ManifestInfo read_manifest(const std::filesystem::path& workspace, const std::filesystem::path& path);
Error read_workspace_file(const std::filesystem::path& workspace, const std::filesystem::path& path,
                          std::size_t limit, std::string& text, const char* size_code);
Error check_instrument_folder(const std::filesystem::path& workspace, const std::string& id);

// The two files kept for undo. The blueprint filename comes from the manifest.
struct SavedInstrument {
    std::string id;
    std::string manifest_id;
    std::string manifest;
    std::string blueprint_name;
    std::string blueprint;
};

// The canonical files that save replaces can exist independently.
struct SaveTarget {
    std::optional<std::string> manifest;
    std::optional<std::string> blueprint;

    std::string digest(const std::string& id, std::uint64_t doc, const std::string& draft) const;
};
Error read_save_target(const std::filesystem::path& workspace, const std::string& id, SaveTarget& target);
ManifestInfo manifest_info(const std::string& text, const std::string& path);

// `ids` gets the instruments of the bundled files. `removed`, when given, gets the instruments that an update
// of the app deleted from the demo workspace.
Error bundled_instruments(const std::filesystem::path& workspace, std::set<std::string>& ids,
                          std::set<std::string>* removed = nullptr);
bool bundled_blueprint_refreshed(const std::filesystem::path& workspace, const std::string& path,
                                 const std::string& saved_text, const std::string& disk_digest);
Error writable_instrument(const std::filesystem::path& workspace, const std::string& id);
Error read_instrument_files(const std::filesystem::path& workspace, const std::string& id, SavedInstrument& out);
Error retarget_instrument(SavedInstrument& files, const std::string& id, bool copy,
                          const std::string& title);
Error check_manifest_id(const std::filesystem::path& root, const std::string& manifest_id,
                        const std::string& except_id, const char* argument);
Error parse_saved_manifest(SavedInstrument& files, const std::string& path);
std::string instrument_digest(const SavedInstrument& files);
Error publish_instrument(const std::filesystem::path& workspace, const SavedInstrument& files, bool history);
Error change_instrument_files(const std::filesystem::path& workspace, const SavedInstrument* before,
                              const SavedInstrument* after, bool history, bool& published);

// The manifest of an instrument written as a blueprint, in the key order of the blueprint format page.
std::string manifest_text(const std::string& manifest_id, const std::string& name, const std::string& version,
                          const std::optional<std::string>& summary, const std::string& blueprint_file);

// "local.<id>" with each `_` replaced by `-`, as the manifest's grammar needs.
std::string manifest_id_for(const std::string& workspace_id);
// The workspace id that a save without an id derives from a blueprint's title:
// its letters and digits in lower case, with one '-' for every other run of
// characters, "d-" before a leading digit, at most 56 characters, and
// "dashboard" for a title with no letter or digit. A save then takes -2, -3 and
// so on when that id is saved already (Session::Impl::default_save_id).
std::string title_save_id(const std::string& title);

// A file name only: no `/`, `\`, `..` segment or control character.
bool plain_file_name(const std::string& name);

// A TOML basic string, quoted and escaped.
std::string toml_quote(const std::string& text);

}  // namespace caliper_builder::session_detail
