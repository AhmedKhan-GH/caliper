#pragma once
// The blueprint of a kind = "blueprint" instrument, read and checked with the builder's blueprint
// library (design/blueprint-format.md). Only a build with CALIPER_WITH_BUILDER
// has this file's definitions: instrument_blueprint.cpp joins caliper_host_lib with
// the blueprint library then, and instrument_loader.h is the part of the loader that
// builds without it. The app opens a blueprint-based instrument's page from an entry's
// blueprint_path with read_blueprint_file().
#include "instrument_loader.h"
#include <caliper_builder/blueprint/blueprint.h>
#include <caliper_builder/blueprint/validate.h>
#include <cstdint>
#include <string>
#include <vector>

namespace caliper_host {

struct BlueprintFile {
    bool ok = false;        // read, parsed and valid; warnings do not count
    // When !ok: the first error, as format_blueprint_diagnostic writes it without
    // the severity, or why the file could not be read. The loader shows it
    // as the entry's status text.
    std::string reason;
    caliper_builder::blueprint::Blueprint blueprint;          // the parsed blueprint, when ok
    // Every error and warning of the blueprint library, in its order, with the
    // line and column of each in the file when known.
    std::vector<BlueprintDiagnostic> diagnostics;
    // What validation learned of each source, when the blueprint parsed.
    std::vector<caliper_builder::blueprint::SourceInfo> sources;
};

// Reads the blueprint file at `blueprint_path` after the checks of the listing again
// (blueprint_file_problem: a regular file, not a symbolic link, at most
// kMaxBlueprintFileBytes), parses it with caliper_builder::blueprint::parse_toml and
// validates it with validate() and `resolver`, locating every diagnostic.
// The loader validates without a resolver, which checks every rule that needs
// only each source's kind.
BlueprintFile read_blueprint_file(const std::string& blueprint_path,
                        const caliper_builder::blueprint::SourceResolver& resolver = {});

// The oldest and newest blueprint format versions the blueprint library reads (caliper_blueprint).
int64_t blueprint_runtime_min_format_version();
int64_t blueprint_runtime_format_version();

} // namespace caliper_host
