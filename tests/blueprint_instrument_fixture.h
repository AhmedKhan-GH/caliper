#pragma once
// Blueprint-based instruments on disk for the loader and command-line tests: a folder
// with a manifest of kind "blueprint" and its blueprint file, and no library
// (docs/instruments/manifest.md).
#include <filesystem>
#include <fstream>
#include <string>

namespace caliper_test {

// A valid blueprint: an instrument with no panels.
inline const char* kValidBlueprint = "caliper_blueprint = 4\n\n[instrument]\ntitle = \"Demo\"\n";

// A blueprint that parses but fails validation: its panel binds a source the blueprint
// does not have, at line 9.
inline const char* kInvalidBlueprint =
    "caliper_blueprint = 4\n"
    "\n"
    "[instrument]\n"
    "title = \"Broken\"\n"
    "\n"
    "[[panel]]\n"
    "id = \"curve\"\n"
    "primitive = \"series\"\n"
    "bind = { y = \"nope.loss\" }\n";

// A valid blueprint with a warning: a source that no panel binds, at line 6.
inline const char* kWarningBlueprint =
    "caliper_blueprint = 4\n"
    "\n"
    "[instrument]\n"
    "title = \"Warned\"\n"
    "\n"
    "[[source]]\n"
    "id = \"metrics\"\n"
    "catalog = \"table:metrics\"\n";

// <dir>/<stem>.caliper.toml naming <stem>.blueprint.toml, and that blueprint holding
// `blueprint_text` (none when `blueprint_text` is null). `extra` is appended to the
// manifest's [instrument] table or after it.
inline void write_blueprint_instrument(const std::filesystem::path& dir, const std::string& stem,
                                  const std::string& id, const std::string& version,
                                  const char* blueprint_text = kValidBlueprint,
                                  const std::string& extra = "") {
    std::filesystem::create_directories(dir);
    std::ofstream(dir / (stem + ".caliper.toml"))
        << "[instrument]\nid = \"" << id << "\"\nname = \"Example blueprint\"\nversion = \"" << version
        << "\"\nkind = \"blueprint\"\nblueprint = \"" << stem << ".blueprint.toml\"\n" << extra;
    if (blueprint_text) std::ofstream(dir / (stem + ".blueprint.toml"), std::ios::binary) << blueprint_text;
}

} // namespace caliper_test
