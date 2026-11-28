#include "instrument_blueprint.h"
#include <caliper_builder/blueprint/format.h>
#include <filesystem>
#include <fstream>
#include <iterator>

namespace fs = std::filesystem;
namespace blueprint = caliper_builder::blueprint;

namespace caliper_host {

static_assert(kMaxBlueprintFileBytes == blueprint::limits::kTextBytes,
              "the loader reads at most what the blueprint library parses");

int64_t blueprint_runtime_min_format_version() { return blueprint::kFormatVersion; }
int64_t blueprint_runtime_format_version() { return blueprint::kLatestFormatVersion; }

namespace {
BlueprintDiagnostic to_host(const blueprint::Diagnostic& d) {
    BlueprintDiagnostic out;
    out.error = d.is_error();
    out.code = d.code;
    out.message = d.message;
    out.path = d.path;
    out.line = d.line;
    out.column = d.column;
    return out;
}
} // namespace

BlueprintFile read_blueprint_file(const std::string& blueprint_path, const blueprint::SourceResolver& resolver) {
    BlueprintFile out;
    const fs::path p(blueprint_path);
    const std::string name = p.filename().string();
    // The file may have changed since the listing: the same checks again.
    if (std::string why = blueprint_file_problem(blueprint_path, "its manifest"); !why.empty()) {
        out.reason = why;
        return out;
    }
    std::ifstream in(p, std::ios::binary);
    std::string text;
    if (in) {
        text.resize(kMaxBlueprintFileBytes + 1);
        in.read(&text[0], (std::streamsize)text.size());
        text.resize((size_t)in.gcount());
    }
    if (!in && !in.eof()) {
        out.reason = "blueprint file " + name + " could not be read";
        return out;
    }
    if (text.size() > kMaxBlueprintFileBytes) {
        out.reason = "blueprint file " + name + " is larger than 512 KiB";
        return out;
    }

    blueprint::ParseResult parsed = blueprint::parse_toml(text);
    std::vector<blueprint::Diagnostic> found;
    if (parsed.ok()) {
        blueprint::ValidationReport report = blueprint::validate(parsed.blueprint, resolver);
        blueprint::locate(report.diagnostics, parsed.positions);
        found = std::move(report.diagnostics);
        out.sources = std::move(report.sources);
    } else {
        found = std::move(parsed.diagnostics);
    }
    for (const blueprint::Diagnostic& d : found) {
        out.diagnostics.push_back(to_host(d));
        if (out.reason.empty() && d.is_error())
            out.reason = format_blueprint_diagnostic(name, out.diagnostics.back(), false);
    }
    out.ok = out.reason.empty();
    if (out.ok) out.blueprint = std::move(parsed.blueprint);
    return out;
}

} // namespace caliper_host
