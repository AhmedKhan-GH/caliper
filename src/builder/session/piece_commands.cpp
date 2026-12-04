// The sources of pieces and the piece commands (piece_commands.h,
// design/programmable-graphics.md: Piece Files, Piece Sources, Versions and
// Pins, Piece Commands).
//
// Every path into the workspace is built from a checked name and version, the
// pieces folder and every folder and file below it is refused when it is a
// link, and a file is read only when its real path is inside
// <workspace>/pieces/ and its size is inside its limit. Writes go to a fresh
// hidden folder beside the version's folder and become the version with one
// rename. The workspace lock serializes publication with demo updates.
#include "caliper_codes.gen.h"

#include <caliper_builder/programs/sandbox.h>
#include <caliper_builder/session/piece_commands.h>
#include <caliper_builder/blueprint/format.h>
#include "names_gen.h"
#include "piece_usage.h"
#include "../workspace_files.h"
#if defined(CALIPER_HAVE_UI_VM)
#include "ui_piece/ui_vm.h"
#endif

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <set>
#include <system_error>
#include <utility>

namespace caliper_builder {

using nlohmann::json;
namespace fs = std::filesystem;
namespace cp = programs;

namespace {

constexpr const char* kPiecesFolder = "pieces";
constexpr std::size_t kManifestBytes = 256 * 1024;  // a piece.toml
constexpr std::size_t kFolderEntries = 64;          // files and folders of one version's folder
constexpr std::size_t kVersionsListed = 4096;       // versions of one name that a listing reads

Error fail(std::string code, std::string message, std::string where = {}) {
    return Error(std::move(code), std::move(message), std::move(where));
}

std::string quote(std::string_view s) { return "\"" + std::string(s.substr(0, 64)) + "\""; }

std::string str_arg(const json& args, const char* key) {
    const auto it = args.find(key);
    return it != args.end() && it->is_string() ? it->get<std::string>() : std::string();
}

std::optional<std::uint32_t> version_arg(const json& args, const char* key = "version") {
    const auto it = args.find(key);
    if (it == args.end() || !it->is_number_integer()) return std::nullopt;
    const auto v = it->get<std::int64_t>();
    if (v < 1 || v > blueprint::piece_limits::kVersionMax) return std::nullopt;
    return static_cast<std::uint32_t>(v);
}

std::optional<blueprint::PieceFrom> from_arg(const json& args) {
    const std::string f = str_arg(args, "from");
    if (f.empty()) return std::nullopt;
    return blueprint::piece_from_from_name(f);
}


// The first error of a decode, as an error of the command.
Error first_error(const std::vector<blueprint::Diagnostic>& ds, const char* code, const std::string& base) {
    for (const blueprint::Diagnostic& d : ds) {
        if (!d.is_error()) continue;
        std::string message = d.message;
        if (d.line > 0) message += " (line " + std::to_string(d.line) + ", column " + std::to_string(d.column) + ")";
        return fail(code ? code : d.code, message, d.path.empty() ? base : base + "." + d.path);
    }
    return {};
}

// ---- base64 of a sample's data (RFC 4648, with padding)

bool base64_decode(std::string_view in, std::string* out) {
    auto value = [](char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    if (in.size() % 4 != 0) return false;
    out->clear();
    out->reserve(in.size() / 4 * 3);
    for (std::size_t i = 0; i < in.size(); i += 4) {
        int v[4];
        int pad = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = in[i + static_cast<std::size_t>(k)];
            if (c == '=' && i + 4 == in.size() && k >= 2) {
                v[k] = 0;
                ++pad;
            } else if (pad > 0 || (v[k] = value(c)) < 0) {
                return false;
            }
        }
        const std::uint32_t n = (std::uint32_t(v[0]) << 18) | (std::uint32_t(v[1]) << 12) | (std::uint32_t(v[2]) << 6) |
                                std::uint32_t(v[3]);
        out->push_back(static_cast<char>((n >> 16) & 0xFF));
        if (pad < 2) out->push_back(static_cast<char>((n >> 8) & 0xFF));
        if (pad < 1) out->push_back(static_cast<char>(n & 0xFF));
    }
    return true;
}

// ---- the workspace's pieces folder

bool is_link(const fs::path& p) {
    std::error_code ec;
    return fs::is_symlink(fs::symlink_status(p, ec));
}

// Whether `real` lies strictly inside `base`; both are canonical.
bool inside(const fs::path& real, const fs::path& base) {
    auto r = real.begin();
    for (auto b = base.begin(); b != base.end(); ++b, ++r)
        if (r == real.end() || *r != *b) return false;
    return r != real.end();
}

// The workspace's pieces folder: <canonical workspace>/pieces. It is refused
// when it is a link or not a folder; `create` makes it when it is absent.
Error pieces_root(const std::string& workspace, bool create, fs::path* root) {
    std::error_code ec;
    if (workspace.empty()) return fail(cp::kPieceBadPath, "The session has no workspace folder for pieces.");
    const fs::path w = fs::canonical(fs::u8path(workspace), ec);
    if (ec || !fs::is_directory(w, ec)) return fail(cp::kPieceBadPath, "The workspace folder cannot be resolved.");
    const fs::path p = w / kPiecesFolder;
    fs::file_status st = fs::symlink_status(p, ec);
    if (fs::is_symlink(st))
        return fail(cp::kPieceBadPath, "The workspace's pieces folder is a link; " +
                                           std::string(caliper_names::kProductAppTitle) + " refuses links there.");
    if (!fs::exists(st) && create) {
        fs::create_directory(p, ec);
        if (ec) return fail(cp::kPieceBadPath, "The workspace's pieces folder cannot be made: " + ec.message() + ".");
        st = fs::symlink_status(p, ec);
    }
    if (fs::exists(st) && (fs::is_symlink(st) || !fs::is_directory(st)))
        return fail(cp::kPieceBadPath, "The workspace's pieces entry is not a folder.");
    *root = p;
    return {};
}

// Reads a regular file of at most `limit` bytes whose real path lies inside
// `root`. A file that does not exist is piece.not_found; a link, another kind
// of entry, a real path outside or a larger file is piece.bad_path.
Error read_inside(const fs::path& root, const fs::path& file, std::size_t limit, std::string* out) {
    std::error_code ec;
    const fs::file_status st = fs::symlink_status(file, ec);
    const std::string shown = file.filename().u8string();
    if (ec || !fs::exists(st)) return fail(cp::kPieceNotFound, "The piece has no file " + shown + ".");
    if (fs::is_symlink(st) || !fs::is_regular_file(st))
        return fail(cp::kPieceBadPath, "The piece's " + shown + " is a link or not a regular file.");
    const fs::path base = fs::canonical(root, ec);
    if (ec) return fail(cp::kPieceBadPath, "The pieces folder cannot be resolved.");
    const fs::path real = fs::canonical(file, ec);
    if (ec || !inside(real, base))
        return fail(cp::kPieceBadPath, "The piece's " + shown + " lies outside the workspace's pieces folder.");
    const std::uintmax_t size = fs::file_size(real, ec);
    if (ec || size > limit)
        return fail(cp::kPieceBadPath,
                    "The piece's " + shown + " holds more than " + std::to_string(limit) + " bytes, its limit.");
    std::ifstream in(real, std::ios::binary);
    out->assign(static_cast<std::size_t>(size), '\0');
    if (!in.read(out->data(), static_cast<std::streamsize>(size)))
        return fail(cp::kPieceBadPath, "The piece's " + shown + " cannot be read.");
    return {};
}

// A version's folder holds no link anywhere, and at most kFolderEntries entries.
Error no_links(const fs::path& folder) {
    std::error_code ec;
    std::size_t n = 0;
    for (fs::recursive_directory_iterator it(folder, fs::directory_options::none, ec), end; !ec && it != end;
         it.increment(ec)) {
        if (++n > kFolderEntries)
            return fail(cp::kPieceBadPath, "The piece's folder holds more entries than a piece has.");
        if (it->is_symlink(ec))
            return fail(cp::kPieceBadPath, "The piece's folder holds the link " + it->path().filename().u8string() +
                                               "; " + std::string(caliper_names::kProductAppTitle) +
                                               " refuses links in a piece.");
        if (it.depth() >= 1) it.disable_recursion_pending();
    }
    if (ec) return fail(cp::kPieceBadPath, "The piece's folder cannot be listed.");
    return {};
}

// A version folder's name: digits without a leading zero, 1 to kVersionMax.
std::optional<std::uint32_t> version_name(const std::string& s) {
    if (s.empty() || s.size() > 7 || s[0] == '0') return std::nullopt;
    std::uint32_t v = 0;
    for (char c : s) {
        if (c < '0' || c > '9') return std::nullopt;
        v = v * 10 + static_cast<std::uint32_t>(c - '0');
    }
    if (v < 1 || v > blueprint::piece_limits::kVersionMax) return std::nullopt;
    return v;
}

// The saved versions of a name in the workspace, ascending.
std::vector<std::uint32_t> workspace_versions(const fs::path& root, const std::string& name) {
    std::vector<std::uint32_t> out;
    if (!cp::check_piece_name(name, 1).ok()) return out;
    const fs::path dir = root / name;
    std::error_code ec;
    if (is_link(dir) || !fs::is_directory(fs::symlink_status(dir, ec))) return out;
    std::size_t seen = 0;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end && seen < kVersionsListed; it.increment(ec), ++seen) {
        if (it->is_symlink(ec) || !it->is_directory(ec)) continue;
        if (auto v = version_name(it->path().filename().u8string())) out.push_back(*v);
    }
    std::sort(out.begin(), out.end());
    return out;
}

// The names of the workspace's pieces.
std::vector<std::string> workspace_names(const fs::path& root) {
    std::vector<std::string> out;
    std::error_code ec;
    if (!fs::is_directory(fs::symlink_status(root, ec))) return out;
    std::size_t seen = 0;
    for (fs::directory_iterator it(root, ec), end; !ec && it != end && seen < kVersionsListed; it.increment(ec), ++seen) {
        const std::string n = it->path().filename().u8string();
        if (!it->is_symlink(ec) && it->is_directory(ec) && cp::check_piece_name(n, 1).ok()) out.push_back(n);
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::string workspace_path(const std::string& name, std::uint32_t version) {
    return std::string(kPiecesFolder) + "/" + name + "/" + std::to_string(version);
}

// One saved version of the workspace, with its hash checked against a hash
// that its manifest gives.
FoundPiece read_workspace_piece(const fs::path& root, const std::string& name, std::uint32_t version) {
    FoundPiece f;
    f.from = blueprint::PieceFrom::workspace;
    if (cp::Verdict v = cp::check_piece_name(name, version); !v.ok()) {
        f.error = fail(v.code, v.message, v.where);
        return f;
    }
    const fs::path folder = root / name / std::to_string(version);
    std::error_code ec;
    if (is_link(root / name) || is_link(folder)) {
        f.error = fail(cp::kPieceBadPath, "The piece's folder is a link; " +
                                              std::string(caliper_names::kProductAppTitle) +
                                              " refuses links in the pieces folder.");
        return f;
    }
    if (!fs::is_directory(fs::symlink_status(folder, ec))) {
        f.error = fail(cp::kPieceNotFound,
                       "The workspace has no piece " + name + " version " + std::to_string(version) + ".");
        return f;
    }
    if (Error e = no_links(folder)) {
        f.error = e;
        return f;
    }
    std::string manifest;
    if (Error e = read_inside(root, folder / "piece.toml", kManifestBytes, &manifest)) {
        f.error = e.code == cp::kPieceNotFound ? fail(cp::kPieceBadManifest, "The piece's folder has no piece.toml.") : e;
        return f;
    }
    blueprint::PieceParse parsed = blueprint::piece_from_toml(manifest);
    if (Error e = first_error(parsed.diagnostics, cp::kPieceBadManifest, "piece.toml")) {
        f.error = e;
        return f;
    }
    f.piece = std::move(parsed.piece);
    if (f.piece.name != name || f.piece.version != version) {
        f.error = fail(cp::kPieceBadManifest, "The manifest names " + f.piece.name + " version " +
                                                  std::to_string(f.piece.version) + ", and its folder is " +
                                                  workspace_path(name, version) + ".");
        return f;
    }
    for (const char* file : blueprint::kPieceFiles) {
        std::string text;
        const std::size_t max_bytes =
            (std::string_view(file) == "ui.luau") ? blueprint::piece_limits::kUiFileBytes
                                                  : blueprint::piece_limits::kFileBytes;
        Error e = read_inside(root, folder / file, max_bytes, &text);
        if (e.code == cp::kPieceNotFound) continue;
        if (e) {
            f.error = e;
            return f;
        }
        f.piece.files[file] = std::move(text);
    }
    const std::string hash = cp::piece_hash(f.piece);
    if (!f.piece.hash.empty() && f.piece.hash != hash) {
        f.error = fail(cp::kPieceHashMismatch, "The piece.toml of " + workspace_path(name, version) +
                                                   " gives a hash that differs from its files' hash " + hash +
                                                   "; a saved version never changes.");
        return f;
    }
    f.piece.hash = hash;
    f.path = workspace_path(name, version);
    return f;
}

fs::path fresh_piece_staging(const fs::path& dir, std::uint32_t version) {
    // A temporary folder that this call makes itself, under a random name: another process that writes
    // to the same workspace has its own, and a folder that exists already is never reused or removed.
    static std::atomic<std::uint64_t> counter{0};
    std::error_code ec;
    fs::path tmp;
    {
        std::random_device rd;
        for (int attempt = 0; attempt < 8 && tmp.empty(); ++attempt) {
            const std::uint64_t r = (std::uint64_t(rd()) << 32) ^ rd() ^ (++counter << 1);
            char hex[17];
            std::snprintf(hex, sizeof hex, "%016llx", static_cast<unsigned long long>(r));
            const fs::path candidate = dir / (".tmp-" + std::to_string(version) + "-" + hex);
            if (fs::create_directory(candidate, ec)) tmp = candidate;   // false: it exists, or ec says why
            else if (ec) break;
        }
    }
    return tmp;
}

// Writes a new version of the workspace: piece.toml with the hash, the WGSL
// files and the samples, into a hidden folder that one rename makes the
// version's folder. A version that exists is piece.exists.
Error write_workspace_piece(const std::string& workspace, const blueprint::Piece& piece,
                            const std::map<std::string, std::string>& samples, std::string* path) {
    if (cp::Verdict v = cp::check_piece_name(piece.name, piece.version); !v.ok()) return fail(v.code, v.message, v.where);
    // Only the file names of a piece reach a path: the WGSL files and
    // sample/<input>.bin for an input name.
    for (const auto& entry : piece.files)
        if (!cp::check_piece_file(piece, entry.first).ok() || entry.first == "piece.toml")
            return fail(cp::kPieceBadPath, "A piece holds no file " + quote(entry.first) + ".");
    for (const auto& entry : samples)
        if (!cp::check_piece_name(entry.first, 1).ok())
            return fail(cp::kPieceBadPath, "A sample names no input " + quote(entry.first) + ".");
    std::error_code ec;
    caliper_workspace::WorkspaceLock lock(fs::u8path(workspace), ec);
    if (ec) return fail(cp::kPieceBadPath, "Cannot lock the workspace: " + ec.message());
    fs::path root;
    if (Error e = pieces_root(workspace, true, &root)) return e;
    const fs::path dir = root / piece.name;
    if (is_link(dir))
        return fail(cp::kPieceBadPath, "The piece's folder is a link; " +
                                           std::string(caliper_names::kProductAppTitle) + " refuses links there.");
    if (!fs::exists(fs::symlink_status(dir, ec))) fs::create_directory(dir, ec);
    if (ec || !fs::is_directory(fs::symlink_status(dir, ec)))
        return fail(cp::kPieceBadPath, "The folder of the piece " + piece.name + " cannot be made.");
    const fs::path final_folder = dir / std::to_string(piece.version);
    if (fs::exists(fs::symlink_status(final_folder, ec)))
        return fail(cp::kPieceExists, "The workspace already has " + piece.name + " version " +
                                          std::to_string(piece.version) + "; a saved version never changes.");
    const fs::path tmp = fresh_piece_staging(dir, piece.version);
    if (tmp.empty()) return fail(cp::kPieceBadPath, "Cannot create a staging folder for the piece.");
    auto write = [&](const fs::path& file, const std::string& bytes) {
        std::ofstream out(file, std::ios::binary | std::ios::trunc);
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        return static_cast<bool>(out);
    };
    bool ok = write(tmp / "piece.toml", blueprint::piece_to_toml(piece));
    for (const auto& [file, text] : piece.files) ok = ok && write(tmp / file, text);
    if (ok && !samples.empty()) {
        ok = fs::create_directory(tmp / "sample", ec) && !ec;
        for (const auto& [input, bytes] : samples) ok = ok && write(tmp / "sample" / (input + ".bin"), bytes);
    }
    if (ok) fs::rename(tmp, final_folder, ec);
    if (!ok || ec) {
        std::error_code ignored;
        fs::remove_all(tmp, ignored);
        if (fs::exists(fs::symlink_status(final_folder, ignored)))
            return fail(cp::kPieceExists, "The workspace already has " + piece.name + " version " +
                                              std::to_string(piece.version) + ".");
        return fail(cp::kPieceBadPath, "The new version could not be written to the workspace.");
    }
    *path = workspace_path(piece.name, piece.version);
    return {};
}

Error remove_workspace_piece(const std::string& workspace, const std::string& name, std::uint32_t version) {
    if (cp::Verdict v = cp::check_piece_name(name, version); !v.ok()) return fail(v.code, v.message, v.where);
    fs::path root;
    if (Error e = pieces_root(workspace, false, &root)) return e;
    const fs::path dir = root / name;
    const fs::path folder = dir / std::to_string(version);
    std::error_code ec;
    if (is_link(dir) || is_link(folder))
        return fail(cp::kPieceBadPath, "The piece's folder is a link; " +
                                           std::string(caliper_names::kProductAppTitle) +
                                           " refuses links in the pieces folder.");
    if (!fs::is_directory(fs::symlink_status(folder, ec)))
        return fail(cp::kPieceNotFound, "The workspace has no piece " + name + " version " + std::to_string(version) + ".");
    const fs::path staging = fresh_piece_staging(root, version);
    if (staging.empty()) return fail(cp::kPieceBadPath, "Cannot create a staging folder for removal.");
    fs::rename(folder, staging / "removed", ec);
    if (ec) {
        const auto message = ec.message();
        fs::remove(staging, ec);
        return fail(cp::kPieceBadPath, "Cannot detach the version folder: " + message + ".");
    }
    // The version is gone. A failed or interrupted cleanup leaves only a private staging folder.
    fs::remove_all(staging, ec);
    if (fs::is_empty(dir, ec) && !ec) fs::remove(dir, ec);
    return {};
}

// ---- messages

json message(const char* severity, const std::string& code, const std::string& text, const std::string& file,
             std::uint32_t line, std::uint32_t column, const std::string& where = {}) {
    json m = {{"severity", severity}, {"code", code}, {"message", text}, {"line", line}, {"column", column}};
    if (!file.empty()) m["file"] = file;
    if (!where.empty()) m["where"] = where;
    return m;
}

json verdict_message(const cp::Verdict& v, const std::string& file) {
    return message("error", v.code, v.message, file, v.line, v.column, v.where);
}

bool has_errors(const json& messages) {
    for (const json& m : messages)
        if (m.value("severity", "") == "error") return true;
    return false;
}

// The lines of a composed module's generated header.
std::string header_of(const cp::Composed& c) {
    for (const cp::Segment& s : c.segments) {
        if (s.part != "header") continue;
        std::size_t begin = 0;
        for (std::uint32_t l = 1; l < s.first_line && begin != std::string::npos; ++l) {
            begin = c.text.find('\n', begin);
            if (begin != std::string::npos) ++begin;
        }
        if (begin == std::string::npos) return std::string();
        std::size_t end = begin;
        for (std::uint32_t l = 0; l < s.lines && end != std::string::npos; ++l) {
            end = c.text.find('\n', end);
            if (end != std::string::npos) ++end;
        }
        return c.text.substr(begin, end == std::string::npos ? std::string::npos : end - begin);
    }
    return std::string();
}

// Composes and compiles each pass of one half, and adds its messages.
void check_half(const blueprint::Piece& piece, const cp::Resolved& resolved, cp::Half half, json& messages, json& passes,
                std::string* header) {
    const bool derive = half == cp::Half::derive;
    const std::size_t n = derive ? piece.derive->passes.size() : piece.draw->passes.size();
    const char* half_name = derive ? "derive" : "draw";
    for (std::size_t i = 0; i < n; ++i) {
        const cp::Composed c = derive ? cp::compose_derive(piece, resolved) : cp::compose_draw(piece, resolved, i);
        if (c.verdict.code == cp::kProgramNotBuilt) {
            messages.push_back(message("warning", cp::kProgramNotBuilt,
                                       std::string("The composer of the ") + half_name +
                                           " half is not in this build, so its passes were not compiled here.",
                                       "", 0, 0));
            return;
        }
        if (!c.verdict.ok()) {
            messages.push_back(verdict_message(c.verdict, ""));
            passes.push_back({{"half", half_name}, {"index", i}, {"ok", false}});
            continue;
        }
        if (header->empty()) *header = header_of(c);
        if (!cp::compiler_available()) {
            if (i == 0)
                messages.push_back(message("warning", cp::kProgramCompilerUnavailable,
                                           "This build has no WGSL compiler, so the passes were not compiled here.", "",
                                           0, 0));
            if (derive) return;
            continue;
        }
        // A derive pass is a program of its entry point alone, with the bindings that it uses.
        const cp::Compiled compiled = derive ? cp::compile_and_reflect_entry(c.text, piece.derive->passes[i].entry)
                                             : cp::compile_and_reflect(c.text);
        bool ok = compiled.verdict.ok();
        if (!ok) {
            const cp::SourcePlace place = cp::source_place(c, compiled.verdict.line, compiled.verdict.column);
            messages.push_back(message("error", compiled.verdict.code, compiled.verdict.message, place.part, place.line,
                                       place.column, std::string(half_name) + ".passes[" + std::to_string(i) + "]"));
            if (derive) {  // one source for all derive passes: its error once
                for (std::size_t k = i; k < n; ++k) passes.push_back({{"half", half_name}, {"index", k}, {"ok", false}});
                return;
            }
        } else {
            const cp::Verdict r = cp::check_piece_reflection(piece, half, i, compiled.reflection);
            if (r.code == cp::kProgramNotBuilt) {
                if (i == 0)
                    messages.push_back(message("warning", cp::kProgramNotBuilt,
                                               "The reflection check of pieces is not in this build.", "", 0, 0));
            } else if (!r.ok()) {
                ok = false;
                messages.push_back(verdict_message(r, ""));
            }
        }
        passes.push_back({{"half", half_name}, {"index", i}, {"ok", ok}});
    }
}

// A piece's summary in piece.list.
json summary(const blueprint::Piece& p, blueprint::PieceFrom from, const blueprint::Blueprint& blueprint) {
    json inputs = json::array(), params = json::array(), outputs = json::array(), pinned = json::array();
    for (const auto& in : p.inputs) inputs.push_back(in.name);
    for (const auto& pa : p.params) params.push_back(pa.name);
    for (const auto& r : p.resources)
        if (r.publish) outputs.push_back(r.id);
    for (const blueprint::Program& prog : blueprint.programs)
        if (prog.piece && prog.piece->name == p.name && prog.piece->version == p.version && prog.piece->from == from)
            pinned.push_back(prog.id);
    return {{"name", p.name},          {"version", p.version}, {"from", blueprint::piece_from_name(from)},
            {"description", p.description}, {"hash", p.hash}, {"draws", p.draw.has_value()},
            {"derives", p.derive.has_value()}, {"inputs", inputs}, {"params", params},
            {"outputs", outputs},       {"pinned_by", pinned}};
}

json pinned_by(const blueprint::Blueprint& blueprint, const std::string& name, std::uint32_t version, blueprint::PieceFrom from) {
    json out = json::array();
    for (const blueprint::Program& p : blueprint.programs)
        if (p.piece && p.piece->name == name && p.piece->version == version && p.piece->from == from)
            out.push_back(p.id);
    return out;
}

// The piece of a command's `piece` argument: the samples' data set aside,
// the rest decoded and checked as piece.check checks it.
struct Given {
    Error error;
    blueprint::Piece piece;
    json check;
    std::map<std::string, std::string> samples;  // input to bytes
};

Given given_piece(const json& args) {
    Given g;
    json piece_json = args.contains("piece") ? args["piece"] : json::object();
    if (piece_json.is_object() && piece_json.contains("sample") && piece_json["sample"].is_array()) {
        for (json& s : piece_json["sample"]) {
            if (!s.is_object() || !s.contains("data")) continue;
            std::string bytes;
            if (!s["data"].is_string() || !base64_decode(s["data"].get<std::string>(), &bytes)) {
                g.error = fail(cp::kPieceBadManifest, "A sample's data is base64 of its raw little-endian elements.",
                               "args.piece.sample");
                return g;
            }
            g.samples[s.value("input", "")] = std::move(bytes);
            s.erase("data");
        }
    }
    g.check = check_piece_json(piece_json, false, &g.piece);
    for (const json& m : g.check["messages"]) {
        if (m.value("severity", "") != "error") continue;
        std::string text = m.value("message", "");
        const std::string file = m.value("file", "");
        if (!file.empty() && m.value("line", 0) > 0)
            text += " (" + file + ", line " + std::to_string(m.value("line", 0)) + ", column " +
                    std::to_string(m.value("column", 0)) + ")";
        g.error = fail(m.value("code", caliper_codes::kPieceBadManifest), text,
                       "args.piece" + (m.contains("where") ? "." + m["where"].get<std::string>() : std::string()));
        return g;
    }
    return g;
}

Error check_samples(const blueprint::Piece& piece, const std::map<std::string, std::string>& samples) {
    // Each sample's bytes match its shape: 4 bytes an element of a tensor
    // input, the layout's stride of a buffer input.
    for (const auto& [input, bytes] : samples) {
        auto it = piece.sample.find(input);
        if (it == piece.sample.end()) {
            return fail(cp::kPieceBadManifest, "A sample names " + quote(input) + ", which is no input.",
                        "args.piece.sample");
        }
        std::uint64_t element = 4;
        for (const auto& in : piece.inputs) {
            cp::ElementLayout l;
            if (in.name == input && in.kind == blueprint::InputKind::buffer && cp::element_layout(in.layout, &l).ok())
                element = l.stride;
        }
        std::uint64_t want = element;
        for (std::uint32_t n : it->second.shape) want = std::min<std::uint64_t>(want * n, std::uint64_t(1) << 40);
        if (want != bytes.size()) {
            return fail(cp::kPieceBadManifest,
                        "The sample of " + quote(input) + " holds " + std::to_string(bytes.size()) +
                            " bytes, and its shape needs " + std::to_string(want) + ".",
                        "args.piece.sample");
        }
    }
    return {};
}

json warnings_of(const json& check) {
    json out = json::array();
    for (const json& m : check["messages"])
        if (m.value("severity", "") == "warning") out.push_back(m);
    return out;
}

// ---- the commands

CommandOutput piece_check(const json& args) {
    blueprint::Piece piece;
    json result = check_piece_json(args.contains("piece") ? args["piece"] : json::object(),
                                   args.value("headers", false), &piece);
    return CommandOutput::ok(std::move(result));
}

CommandOutput piece_list(const json& args, const blueprint::Blueprint& blueprint, const std::string& workspace,
                         const PieceLibrary& library) {
    const std::optional<blueprint::PieceFrom> from = from_arg(args);
    const std::string match = str_arg(args, "match");
    auto wanted = [&](blueprint::PieceFrom f, const std::string& name) {
        return (!from || *from == f) && (match.empty() || name.find(match) != std::string::npos);
    };
    json list = json::array();
    Error usage_warning;
    for (const blueprint::Piece& p : library.pieces())
        if (wanted(blueprint::PieceFrom::library, p.name)) list.push_back(summary(p, blueprint::PieceFrom::library, blueprint));
    fs::path root;
    if (!from || *from == blueprint::PieceFrom::workspace) {
        if (!pieces_root(workspace, false, &root)) {
            PieceUsage usage;
            usage_warning = saved_piece_usage(workspace, usage);
            for (const std::string& name : workspace_names(root)) {
                if (!wanted(blueprint::PieceFrom::workspace, name)) continue;
                for (std::uint32_t v : workspace_versions(root, name)) {
                    FoundPiece f = read_workspace_piece(root, name, v);
                    if (f.error) continue;
                    json row = summary(f.piece, blueprint::PieceFrom::workspace, blueprint);
                    row["instruments"] = usage[{name, v}];
                    list.push_back(std::move(row));
                }
            }
        }
    }
    for (const blueprint::Piece& p : blueprint.pieces) {
        if (!wanted(blueprint::PieceFrom::inline_piece, p.name)) continue;
        blueprint::Piece q = p;
        q.hash = cp::piece_hash(p);
        list.push_back(summary(q, blueprint::PieceFrom::inline_piece, blueprint));
    }
    json modules = json::array();
    for (std::string_view m : cp::lib_modules()) modules.push_back(std::string(m));
    json result = {{"pieces", std::move(list)}, {"modules", std::move(modules)}};
    if (usage_warning) result["usage_warning"] = usage_warning.message;
    return CommandOutput::ok(std::move(result));
}

CommandOutput piece_show(const json& args, const blueprint::Blueprint& blueprint, const std::string& workspace,
                         const PieceLibrary& library) {
    const std::string name = str_arg(args, "name");
    const std::optional<std::uint32_t> version = version_arg(args);
    std::vector<blueprint::PieceFrom> order = {blueprint::PieceFrom::library, blueprint::PieceFrom::workspace,
                                          blueprint::PieceFrom::inline_piece};
    if (auto f = from_arg(args)) order = {*f};
    FoundPiece found;
    for (blueprint::PieceFrom f : order) {
        found = find_piece(library, workspace, blueprint, f, name, version);
        if (found.error.code != cp::kPieceNotFound) break;
    }
    if (found.error) return CommandOutput::fail(found.error);
    return CommandOutput::ok({{"piece", blueprint::to_json(found.piece)},
                              {"from", blueprint::piece_from_name(found.from)},
                              {"path", found.path.empty() ? json(nullptr) : json(found.path)},
                              {"pinned_by", pinned_by(blueprint, found.piece.name, found.piece.version, found.from)}});
}

// A new workspace version inherits sample bytes only for matching sample declarations.
Error inherit_samples(const fs::path& root, const blueprint::Piece& source, const blueprint::Piece& target,
                      std::map<std::string, std::string>& samples) {
    const fs::path folder = root / source.name / std::to_string(source.version);
    for (const auto& [input, spec] : target.sample) {
        if (samples.count(input)) continue;
        const auto it = source.sample.find(input);
        if (it == source.sample.end() || !(it->second == spec))
            return fail(cp::kPieceBadManifest, "Supply the sample data for " + input + ".", "args.piece.sample");
        if (Error e = read_inside(folder, folder / "sample" / (input + ".bin"),
                                  blueprint::piece_limits::kSampleBytes, &samples[input])) return e;
    }
    return {};
}

CommandOutput piece_copy(const json& args, const blueprint::Blueprint& blueprint, const std::string& workspace,
                         const PieceLibrary& library) {
    const std::string name = str_arg(args, "name");
    const std::string as = args.contains("as") ? str_arg(args, "as") : name;
    if (cp::Verdict v = cp::check_piece_name(name, 1); !v.ok()) return CommandOutput::fail(fail(v.code, v.message, "args.name"));
    if (cp::Verdict v = cp::check_piece_name(as, 1); !v.ok()) return CommandOutput::fail(fail(v.code, v.message, "args.as"));
    const auto from = from_arg(args).value_or(blueprint::PieceFrom::library);
    FoundPiece source = find_piece(library, workspace, blueprint, from, name, version_arg(args));
    if (source.error) return CommandOutput::fail(source.error);
    fs::path root;
    if (Error e = pieces_root(workspace, false, &root)) return CommandOutput::fail(e);
    if (!workspace_versions(root, as).empty())
        return CommandOutput::fail(fail(cp::kPieceExists,
                                        "The workspace already has the piece " + as +
                                            "; copy it as another name, or write its next version with piece.update.",
                                        "args.as"));
    blueprint::Piece copy = source.piece;
    std::map<std::string, std::string> samples;
    if (from == blueprint::PieceFrom::workspace) {
        if (const auto v = cp::check_piece_manifest(copy); !v.ok())
            return CommandOutput::fail(fail(v.code, v.message, v.where));
        if (Error e = inherit_samples(root, source.piece, copy, samples)) return CommandOutput::fail(e);
        if (Error e = check_samples(copy, samples)) return CommandOutput::fail(e);
    } else {
        copy.sample.clear();  // Library and inline pieces carry no binary sample files.
    }
    copy.name = as;
    copy.version = 1;
    copy.hash = cp::piece_hash(copy);
    std::string path;
    if (Error e = write_workspace_piece(workspace, copy, samples, &path)) return CommandOutput::fail(e);
    return CommandOutput::ok({{"name", copy.name}, {"version", copy.version}, {"hash", copy.hash}, {"path", path}});
}

}  // namespace

CommandOutput update_workspace_piece(const json& args, const std::string& workspace, const PieceLibrary& library,
                                     blueprint::Blueprint& after, const blueprint::SourceResolver& resolver) {
    Given g = given_piece(args);
    if (g.error) return CommandOutput::fail(g.error);
    blueprint::Piece piece = std::move(g.piece);
    fs::path root;
    if (Error e = pieces_root(workspace, false, &root)) return CommandOutput::fail(e);
    const std::vector<std::uint32_t> saved = workspace_versions(root, piece.name);
    const bool explicit_version = args.contains("piece") && args["piece"].is_object() && args["piece"].contains("version");
    if (!explicit_version) {
        piece.version = saved.empty() ? 1 : saved.back() + 1;
        if (piece.version > blueprint::piece_limits::kVersionMax)
            return CommandOutput::fail(fail(cp::kPieceBadName, "The piece has no version left.", "args.piece.version"));
    } else if (!saved.empty() && piece.version <= saved.back()) {
        return CommandOutput::fail(fail(cp::kPieceExists,
                                        "The workspace has " + piece.name + " up to version " +
                                            std::to_string(saved.back()) +
                                            "; a new version is above every saved one, and saved versions never change.",
                                        "args.piece.version"));
    }
    const std::string hash = cp::piece_hash(piece);
    if (!piece.hash.empty() && explicit_version && piece.hash != hash)
        return CommandOutput::fail(fail(cp::kPieceHashMismatch,
                                        "The given hash differs from the piece's hash " + hash + ".", "args.piece.hash"));
    piece.hash = hash;
    if (const auto base = version_arg(args, "base_version")) {
        const auto source = read_workspace_piece(root, piece.name, *base);
        if (source.error) return CommandOutput::fail(source.error);
        if (Error e = inherit_samples(root, source.piece, piece, g.samples)) return CommandOutput::fail(e);
        std::set<std::string> changed;
        for (auto& program : after.programs) {
            auto& pin = program.piece;
            if (!pin || pin->from != blueprint::PieceFrom::workspace || pin->name != piece.name || pin->version != *base)
                continue;
            if (!pin->hash.empty() && pin->hash != source.piece.hash)
                return CommandOutput::fail(fail(cp::kPieceHashMismatch, "The starting version differs from the pin of " + program.id + "."));
            pin->version = piece.version;
            pin->hash = piece.hash;
            changed.insert(program.id);
        }
        // Check each changed program and each consumer of its published resources before the write.
        for (const auto& program : after.programs) {
            bool affected = changed.count(program.id) != 0;
            for (const auto& [input, target] : program.bind) {
                const auto slash = target.find('/');
                if (target.rfind("program:", 0) == 0 && slash != std::string::npos)
                    affected |= changed.count(target.substr(8, slash - 8)) != 0;
            }
            if (!affected) continue;
            if (Error e = complete_instance(library, workspace, after, program.id, resolver, nullptr, &piece))
                return CommandOutput::fail(e);
        }
    }
    if (Error e = check_samples(piece, g.samples)) return CommandOutput::fail(e);
    std::string path;
    if (Error e = write_workspace_piece(workspace, piece, g.samples, &path)) return CommandOutput::fail(e);
    return CommandOutput::ok({{"name", piece.name},
                              {"version", piece.version},
                              {"hash", piece.hash},
                              {"path", path},
                              {"messages", warnings_of(g.check)}});
}

namespace {

CommandOutput piece_remove(const json& args, const blueprint::Blueprint& blueprint, const std::string& workspace,
                           const PieceLibrary& library, bool retained_by_history) {
    const std::string name = str_arg(args, "name");
    const std::optional<std::uint32_t> version = version_arg(args);
    if (!version) return CommandOutput::fail(fail(cp::kPieceBadName, "piece.remove needs a version.", "args.version"));
    if (cp::Verdict v = cp::check_piece_name(name, *version); !v.ok())
        return CommandOutput::fail(fail(v.code, v.message, "args." + v.where));
    if (from_arg(args).value_or(blueprint::PieceFrom::workspace) != blueprint::PieceFrom::workspace)
        return CommandOutput::fail(fail(cp::kPieceReadOnly, "Only workspace piece versions permit removal.", "args.from"));
    std::error_code ec;
    caliper_workspace::WorkspaceLock lock(fs::u8path(workspace), ec);
    if (ec) return CommandOutput::fail(fail(cp::kPieceBadPath, "Cannot lock the workspace: " + ec.message()));
    PieceUsage usage;
    if (Error e = saved_piece_usage(workspace, usage)) return CommandOutput::fail(e);
    const auto& instruments = usage[{name, *version}];
    if (!instruments.empty()) {
        std::string ids;
        for (const auto& id : instruments) ids += (ids.empty() ? "" : ", ") + id;
        return CommandOutput::fail(fail(cp::kPieceInUse, "Cannot remove " + name + " version " + std::to_string(*version) +
                                       ". Saved instruments with this pin include " + ids + ".", "args.name"));
    }
    const json users = pinned_by(blueprint, name, *version, blueprint::PieceFrom::workspace);
    if (!users.empty())
        return CommandOutput::fail(fail(cp::kPieceInUse,
                                        "The program " + users[0].get<std::string>() + " of the open blueprint pins " + name +
                                            " version " + std::to_string(*version) +
                                            "; pin another version with program.patch first.",
                                        "args.name"));
    if (retained_by_history)
        return CommandOutput::fail(fail(cp::kPieceInUse, "Undo or Redo still needs " + name + " version " +
                                       std::to_string(*version) + ".", "args.name"));
    Error e = remove_workspace_piece(workspace, name, *version);
    if (e.code == cp::kPieceNotFound && library.find(name, *version))
        return CommandOutput::fail(fail(cp::kPieceReadOnly,
                                        "The piece " + name + " version " + std::to_string(*version) +
                                            " is a library piece, which never changes; only workspace pieces are removed.",
                                        "args.name"));
    if (e) return CommandOutput::fail(e);
    return CommandOutput::ok({{"name", name}, {"version", *version}, {"removed", true}});
}

}  // namespace

// ---- the library

PieceLibrary::PieceLibrary(const std::vector<programs::LibraryFile>& files) : files_(files) {
    // Each pieces/<name>/<version>/piece.toml with the WGSL files beside it.
    std::map<std::string, std::map<std::string, std::string>> folders;
    for (const programs::LibraryFile& f : files_) {
        const std::string path(f.path);
        if (path.rfind("pieces/", 0) != 0) continue;
        const std::size_t cut = path.rfind('/');
        folders[path.substr(0, cut)][path.substr(cut + 1)] = std::string(f.text);
    }
    for (auto& [folder, texts] : folders) {
        auto manifest = texts.find("piece.toml");
        if (manifest == texts.end()) continue;
        blueprint::PieceParse parsed = blueprint::piece_from_toml(manifest->second);
        if (!parsed.ok()) continue;
        blueprint::Piece p = std::move(parsed.piece);
        if ("pieces/" + p.name + "/" + std::to_string(p.version) != folder) continue;
        for (const char* file : blueprint::kPieceFiles)
            if (auto it = texts.find(file); it != texts.end()) p.files[file] = it->second;
        const std::string hash = cp::piece_hash(p);
        if (!p.hash.empty() && p.hash != hash) continue;
        p.hash = hash;
        pieces_.push_back(std::move(p));
    }
    std::sort(pieces_.begin(), pieces_.end(), [](const blueprint::Piece& a, const blueprint::Piece& b) {
        return a.name != b.name ? a.name < b.name : a.version < b.version;
    });
}

const PieceLibrary& PieceLibrary::builtin() {
    static const PieceLibrary library(programs::library_files());
    return library;
}

const blueprint::Piece* PieceLibrary::find(std::string_view name, std::optional<std::uint32_t> version) const {
    const blueprint::Piece* best = nullptr;
    for (const blueprint::Piece& p : pieces_)
        if (p.name == name && (!version || p.version == *version)) best = &p;
    return best;
}

// ---- finding and resolving

FoundPiece find_piece(const PieceLibrary& library, const std::string& workspace, const blueprint::Blueprint& blueprint,
                      blueprint::PieceFrom from, std::string_view name_view, std::optional<std::uint32_t> version) {
    FoundPiece f;
    f.from = from;
    const std::string name(name_view);
    if (cp::Verdict v = cp::check_piece_name(name, version.value_or(1)); !v.ok()) {
        f.error = fail(v.code, v.message, v.where);
        return f;
    }
    const std::string which = name + (version ? " version " + std::to_string(*version) : std::string());
    switch (from) {
        case blueprint::PieceFrom::library: {
            const blueprint::Piece* p = library.find(name, version);
            if (!p) {
                f.error = fail(cp::kPieceNotFound, "The library has no piece " + which + ".");
                return f;
            }
            f.piece = *p;
            f.path = "caliper://library/pieces/" + p->name + "/" + std::to_string(p->version) + "/";
            return f;
        }
        case blueprint::PieceFrom::workspace: {
            fs::path root;
            if (Error e = pieces_root(workspace, false, &root)) {
                f.error = e;
                return f;
            }
            std::uint32_t v = 0;
            if (version) {
                v = *version;
            } else {
                const std::vector<std::uint32_t> saved = workspace_versions(root, name);
                if (saved.empty()) {
                    f.error = fail(cp::kPieceNotFound, "The workspace has no piece " + which + ".");
                    return f;
                }
                v = saved.back();
            }
            return read_workspace_piece(root, name, v);
        }
        case blueprint::PieceFrom::inline_piece: {
            const blueprint::Piece* best = nullptr;
            for (const blueprint::Piece& p : blueprint.pieces)
                if (p.name == name && (!version || p.version == *version) && (!best || p.version > best->version))
                    best = &p;
            if (!best) {
                f.error = fail(cp::kPieceNotFound, "The open blueprint has no inline piece " + which + ".");
                return f;
            }
            f.piece = *best;
            const std::string hash = cp::piece_hash(*best);
            if (!best->hash.empty() && best->hash != hash)
                f.error = fail(cp::kPieceHashMismatch, "The inline piece " + name + " gives the hash " + best->hash +
                                                           ", and its text has the hash " + hash + ".");
            f.piece.hash = hash;
            return f;
        }
    }
    return f;
}

FoundPiece resolve_pin(const PieceLibrary& library, const std::string& workspace, const blueprint::Blueprint& blueprint,
                       const blueprint::PieceRef& pin) {
    FoundPiece f = find_piece(library, workspace, blueprint, pin.from, pin.name, pin.version);
    const std::string which = pin.name + " version " + std::to_string(pin.version);
    if (f.error.code == cp::kPieceNotFound) {
        f.error = fail(cp::kPieceMissing,
                       "The program pins the piece " + which + " from " + blueprint::piece_from_name(pin.from) +
                           ", which that source lacks; restore it, or pin an existing version with program.patch.",
                       "piece");
        return f;
    }
    if (f.error) return f;
    if (!pin.hash.empty() && pin.hash != f.piece.hash)
        f.error = fail(cp::kPieceHashMismatch,
                       "The program pins " + which + " with the hash " + pin.hash + ", and the piece has the hash " +
                           f.piece.hash + "; restore the folder, or pin the piece again with program.patch.",
                       "piece.hash");
    return f;
}

std::string pin_without_hash_message(const blueprint::PieceRef& pin) {
    return "The pin of " + pin.name + " version " + std::to_string(pin.version) +
           " has no hash; a pin in a blueprint needs the piece's hash, which piece.check gives, and program.patch "
           "writes it into a pin without one.";
}

FoundPiece resolve_blueprint_pin(const PieceLibrary& library, const std::string& workspace, const blueprint::Blueprint& blueprint,
                            const blueprint::PieceRef& pin) {
    if (pin.hash.empty()) {
        FoundPiece f;
        f.error = fail(caliper_codes::kBlueprintMissingKey, pin_without_hash_message(pin), "piece.hash");
        return f;
    }
    return resolve_pin(library, workspace, blueprint, pin);
}

namespace {

FoundPiece resolve_for_edit(const PieceLibrary& library, const std::string& workspace, const blueprint::Blueprint& blueprint,
                            const blueprint::PieceRef& pin, const blueprint::Piece* candidate) {
    if (candidate && pin.from == blueprint::PieceFrom::workspace && pin.name == candidate->name &&
        pin.version == candidate->version && pin.hash == candidate->hash)
        return {{}, *candidate, pin.from, {}};
    return resolve_pin(library, workspace, blueprint, pin);
}

}  // namespace

Error check_instance(const PieceLibrary& library, const std::string& workspace, const blueprint::Blueprint& blueprint,
                     const blueprint::Program& program, const blueprint::Piece& piece, const blueprint::SourceResolver& resolver,
                     const blueprint::Piece* candidate) {
    for (const auto& [name, target] : program.bind) {
        const blueprint::PieceInput* input = nullptr;
        for (const blueprint::PieceInput& in : piece.inputs)
            if (in.name == name) input = &in;
        if (!input)
            return fail(cp::kPieceBadBinding, "The piece " + piece.name + " has no input " + quote(name) + ".",
                        "bind." + name);
    }
    for (const blueprint::PieceInput& in : piece.inputs) {
        const std::string where = "bind." + in.name;
        auto it = program.bind.find(in.name);
        if (it == program.bind.end() && in.optional) continue;   // the piece reads it as empty
        if (it == program.bind.end())
            return fail(cp::kPieceBadBinding,
                        "The input " + quote(in.name) + " of the piece " + piece.name + " is unbound; bind it to " +
                            (in.kind == blueprint::InputKind::tensor ? "live:<tensor>." : "program:<id>/<resource>."),
                        where);
        const std::string& target = it->second;
        if (in.kind == blueprint::InputKind::tensor) {
            if (target.rfind("live:", 0) != 0)
                return fail(cp::kPieceBadBinding, "The tensor input " + quote(in.name) + " binds live:<tensor>.", where);
            if (!resolver) continue;
            const std::optional<blueprint::ResolvedSource> r = resolver(target);
            if (!r || r->dtype.empty() || !r->shape) continue;
            const cp::Verdict v =
                cp::check_tensor_binding(in, r->dtype, static_cast<std::uint32_t>(r->shape->size()));
            if (!v.ok()) return fail(v.code, v.message, where);
            continue;
        }
        const std::size_t slash = target.find('/');
        if (target.rfind("program:", 0) != 0 || slash == std::string::npos)
            return fail(cp::kPieceBadBinding, "The buffer input " + quote(in.name) + " binds program:<id>/<resource>.",
                        where);
        const std::string other_id = target.substr(8, slash - 8);
        const std::string resource = target.substr(slash + 1);
        const blueprint::Program* other = blueprint.find_program(other_id);
        if (!other || !other->piece)
            return fail(cp::kPieceBadBinding, "The binding names " + quote(other_id) +
                                                  ", which is no program of a piece in the open blueprint.",
                        where);
        const FoundPiece op = resolve_for_edit(library, workspace, blueprint, *other->piece, candidate);
        if (op.error)
            return fail(cp::kPieceBadBinding, "The program " + other_id + " cannot be resolved: " + op.error.message,
                        where);
        const blueprint::Resource* published = nullptr;
        for (const blueprint::Resource& r : op.piece.resources)
            if (r.id == resource && r.publish && r.kind == blueprint::ResourceKind::buffer) published = &r;
        if (!published)
            return fail(cp::kPieceBadBinding,
                        "The piece of " + other_id + " publishes no buffer " + quote(resource) + ".", where);
        if (cp::Verdict v = cp::check_buffer_binding(in, published->layout); !v.ok())
            return fail(v.code, v.message, where);
    }
    for (const auto& kv : program.params) {
        bool known = false;
        for (const blueprint::PieceParam& p : piece.params) known = known || p.name == kv.first;
        if (!known)
            return fail(cp::kProgramParamsMismatch,
                        "The piece " + piece.name + " has no parameter " + quote(kv.first) + ".", "params." + kv.first);
    }
    if (piece.draw && !program.panel)
        return fail(caliper_codes::kBlueprintMissingKey,
                    "The piece " + piece.name + " draws, so its program names a scene or ui panel.", "panel");
    if (piece.ui && !program.panel)
        return fail(caliper_codes::kBlueprintMissingKey,
                    "The piece " + piece.name + " has a UI script, so its program names a ui panel.", "panel");
    if (program.panel && !program.panel->empty()) {
        if (const blueprint::Panel* target = blueprint.find_panel(*program.panel)) {
            if (target->primitive == blueprint::Primitive::ui) {
                if (!piece.ui && !piece.draw)
                    return fail(cp::kProgramBadTarget,
                                "The piece " + piece.name +
                                    " has neither a UI script nor a draw half; it cannot target ui panel " +
                                    *program.panel + ".",
                                "panel");
                if (piece.ui) {
                    for (const blueprint::Program& existing : blueprint.programs) {
                        if (existing.id == program.id) continue;
                        if (!existing.panel || *existing.panel != *program.panel || !existing.piece) continue;
                        const FoundPiece other = resolve_for_edit(library, workspace, blueprint, *existing.piece, candidate);
                        if (!other.error && other.piece.ui)
                            return fail(cp::kProgramBadTarget,
                                        "The ui panel " + *program.panel + " already has the UI program " +
                                            existing.id + "; a ui panel hosts at most one UI program.",
                                        "panel");
                    }
                }
            } else if (target->primitive == blueprint::Primitive::scene) {
                if (!piece.draw)
                    return fail(cp::kProgramBadTarget,
                                "The piece " + piece.name +
                                    " has no draw half, so its program cannot target scene panel " + *program.panel + ".",
                                "panel");
            }
        }
    }
    return {};
}

namespace {

// The camera of each program of `blueprint` whose pin resolves to a piece that draws in a panel, in
// the blueprint's order: the program's index and the camera.
struct DrawnCamera {
    std::size_t index = 0;
    blueprint::CameraMode camera = blueprint::CameraMode::orbit;
};
std::map<std::string, std::vector<DrawnCamera>> panel_cameras(const PieceLibrary& library, const std::string& workspace,
                                                              const blueprint::Blueprint& blueprint,
                                                              const blueprint::Piece* candidate = nullptr) {
    std::map<std::string, std::vector<DrawnCamera>> out;
    for (std::size_t i = 0; i < blueprint.programs.size(); ++i) {
        const blueprint::Program& p = blueprint.programs[i];
        if (!p.piece || !p.panel || p.panel->empty()) continue;
        const FoundPiece found = resolve_for_edit(library, workspace, blueprint, *p.piece, candidate);
        if (found.error || !found.piece.draw) continue;
        out[*p.panel].push_back({i, found.piece.draw->camera});
    }
    return out;
}

std::string camera_conflict_message(const std::string& program, blueprint::CameraMode camera, const std::string& other,
                                    blueprint::CameraMode other_camera, const std::string& panel) {
    return "The program " + program + " selects the camera " + blueprint::camera_mode_name(camera) + ", and the program " +
           other + " of the panel " + panel + " selects " + blueprint::camera_mode_name(other_camera) +
           "; the programs of one panel share its camera.";
}

}  // namespace

std::vector<blueprint::Diagnostic> check_panel_cameras(const PieceLibrary& library, const std::string& workspace,
                                                  const blueprint::Blueprint& blueprint) {
    std::vector<blueprint::Diagnostic> out;
    for (const auto& [panel, drawn] : panel_cameras(library, workspace, blueprint)) {
        const DrawnCamera& first = drawn.front();
        for (const DrawnCamera& d : drawn) {
            if (d.camera == first.camera) continue;
            blueprint::Diagnostic diag;
            diag.code = cp::kProgramCameraConflict;
            diag.message = camera_conflict_message(blueprint.programs[d.index].id, d.camera, blueprint.programs[first.index].id,
                                                   first.camera, panel);
            diag.path = "program[" + std::to_string(d.index) + "].piece";
            out.push_back(std::move(diag));
        }
    }
    return out;
}

Error complete_instance(const PieceLibrary& library, const std::string& workspace, blueprint::Blueprint& after,
                        const std::string& id, const blueprint::SourceResolver& resolver, json* args,
                        const blueprint::Piece* candidate) {
    blueprint::Program* program = nullptr;
    for (blueprint::Program& p : after.programs)
        if (p.id == id) program = &p;
    if (!program || !program->piece) return {};
    const FoundPiece found = resolve_for_edit(library, workspace, after, *program->piece, candidate);
    if (found.error) return fail(found.error.code, found.error.message, "args." + found.error.where);
    if (program->piece->hash.empty() && !candidate) {
        program->piece->hash = found.piece.hash;
        if (args && args->is_object()) {
            if (args->contains("patch") && (*args)["patch"].is_object()) {
                (*args)["patch"]["piece"] = blueprint::to_json(*program->piece);
            } else if (args->contains("piece") && (*args)["piece"].is_object()) {
                (*args)["piece"]["hash"] = found.piece.hash;
            } else if (args->contains("inline")) {
                (*args)["piece"] = blueprint::to_json(*program->piece);
            }
        }
    }
    if (Error e = check_instance(library, workspace, after, *program, found.piece, resolver, candidate))
        return fail(e.code, e.message, "args." + e.where);
    if (found.piece.draw && program->panel) {
        const auto cameras = panel_cameras(library, workspace, after, candidate);
        const auto it = cameras.find(*program->panel);
        const blueprint::CameraMode mine = found.piece.draw->camera;
        if (it != cameras.end())
            for (const DrawnCamera& d : it->second)
                if (d.camera != mine)
                    return fail(cp::kProgramCameraConflict,
                                camera_conflict_message(id, mine, after.programs[d.index].id, d.camera, *program->panel),
                                "args.piece");
    }
    return {};
}

json check_piece_json(const json& piece_json, bool headers, blueprint::Piece* out) {
    json messages = json::array();
    json passes = json::array();
    json result = {{"ok", false}, {"hash", nullptr}, {"messages", json::array()}, {"passes", json::array()},
                   {"headers", {{"derive", ""}, {"draw", ""}}}};
    blueprint::PieceParse parsed = blueprint::piece_from_json_value(piece_json, "");
    for (const blueprint::Diagnostic& d : parsed.diagnostics)
        messages.push_back(message(d.is_error() ? "error" : "warning", d.code, d.message, "piece.toml", 0, 0, d.path));
    if (!parsed.ok()) {
        result["messages"] = std::move(messages);
        return result;
    }
    blueprint::Piece piece = std::move(parsed.piece);
    // piece.check and piece.update take the name alone: a missing version is 1.
    const cp::Verdict manifest = cp::check_piece_manifest(piece);
    if (!manifest.ok())
        messages.push_back(verdict_message(manifest, manifest.where == "ui.luau" ? "ui.luau" : "piece.toml"));
    for (const auto& [file, text] : piece.files) {
        if (file == "ui.luau") continue;
        const cp::Verdict v = cp::check_piece_source(text, blueprint::piece_limits::kFileBytes);
        if (!v.ok()) messages.push_back(verdict_message(v, file));
    }
    const std::string hash = cp::piece_hash(piece);
    result["hash"] = hash;
    if (!piece.hash.empty() && piece.hash != hash)
        messages.push_back(message("error", cp::kPieceHashMismatch,
                                   "The given hash differs from the piece's hash " + hash + ".", "piece.toml", 0, 0,
                                   "hash"));
    if (!has_errors(messages)) {
        const cp::Resolved resolved = cp::resolve_imports(piece);
        if (!resolved.verdict.ok()) {
            messages.push_back(verdict_message(resolved.verdict, resolved.verdict.line ? resolved.verdict.where : "piece.toml"));
        } else {
            std::string derive_header, draw_header;
            if (piece.derive) check_half(piece, resolved, cp::Half::derive, messages, passes, &derive_header);
            if (piece.draw) check_half(piece, resolved, cp::Half::draw, messages, passes, &draw_header);
            if (headers) result["headers"] = {{"derive", derive_header}, {"draw", draw_header}};
        }
#if defined(CALIPER_HAVE_UI_VM)
        if (piece.ui) {
            if (auto it = piece.files.find("ui.luau"); it != piece.files.end() && !it->second.empty()) {
                const caliper_ui::UiPieceAnalysis analysis = caliper_ui::analyze_ui_piece(it->second);
                for (const caliper_ui::UiLintFinding& f : analysis.lint) {
                    messages.push_back(message("warning", f.code, f.message, "ui.luau",
                                               f.line > 0 ? static_cast<std::uint32_t>(f.line) : 0u,
                                               f.column > 0 ? static_cast<std::uint32_t>(f.column) : 0u));
                }
            }
        }
#endif
    }
    result["ok"] = !has_errors(messages);
    result["messages"] = std::move(messages);
    result["passes"] = std::move(passes);
    if (out) {
        piece.hash = hash;
        *out = std::move(piece);
    }
    return result;
}

PieceSave save_inline_piece(const std::string& workspace, const blueprint::Blueprint& blueprint, const json& args, bool dry) {
    PieceSave out;
    const std::string name = str_arg(args, "name");
    const std::optional<std::uint32_t> version = version_arg(args);
    const FoundPiece found =
        find_piece(PieceLibrary::builtin(), workspace, blueprint, blueprint::PieceFrom::inline_piece, name, version);
    if (found.error) {
        out.error = fail(found.error.code, found.error.message, "args.name");
        return out;
    }
    blueprint::Piece piece = found.piece;
    const json check = check_piece_json(blueprint::to_json(piece), false, nullptr);
    for (const json& m : check["messages"]) {
        if (m.value("severity", "") != "error") continue;
        out.error = fail(m.value("code", caliper_codes::kPieceBadManifest), m.value("message", ""), "args.name");
        return out;
    }
    fs::path root;
    if (Error e = pieces_root(workspace, false, &root)) {
        out.error = e;
        return out;
    }
    const std::vector<std::uint32_t> saved = workspace_versions(root, piece.name);
    if (std::find(saved.begin(), saved.end(), piece.version) != saved.end()) {
        out.error = fail(cp::kPieceExists,
                         "The workspace already has " + piece.name + " version " + std::to_string(piece.version) +
                             "; give the inline piece another version first.",
                         "args.name");
        return out;
    }
    std::string path = workspace_path(piece.name, piece.version);
    if (!dry) {
        if (Error e = write_workspace_piece(workspace, piece, {}, &path)) {
            out.error = e;
            return out;
        }
    }
    out.after = blueprint;
    auto& pieces = out.after.pieces;
    pieces.erase(std::remove_if(pieces.begin(), pieces.end(),
                                [&](const blueprint::Piece& p) { return p.name == piece.name && p.version == piece.version; }),
                 pieces.end());
    json programs = json::array();
    for (blueprint::Program& p : out.after.programs) {
        if (!p.piece || p.piece->from != blueprint::PieceFrom::inline_piece || p.piece->name != piece.name ||
            p.piece->version != piece.version)
            continue;
        p.piece->from = blueprint::PieceFrom::workspace;
        p.piece->hash = piece.hash;
        programs.push_back(p.id);
    }
    out.result = {{"name", piece.name},   {"version", piece.version}, {"hash", piece.hash},
                  {"path", path},         {"programs", programs},     {"messages", warnings_of(check)},
                  {"applied", !dry}};
    return out;
}

CommandOutput piece_command(const CommandContext& context, const blueprint::Blueprint& blueprint, const std::string& workspace) {
    return piece_command(context, blueprint, workspace, PieceLibrary::builtin());
}

CommandOutput piece_command(const CommandContext& context, const blueprint::Blueprint& blueprint, const std::string& workspace,
                            const PieceLibrary& library, bool retained_by_history) {
    const std::string& name = context.invocation.name;
    const json& args = context.invocation.args;
    try {
        if (name == "piece.check") return piece_check(args);
        if (name == "piece.list") return piece_list(args, blueprint, workspace, library);
        if (name == "piece.show") return piece_show(args, blueprint, workspace, library);
        if (name == "piece.copy") return piece_copy(args, blueprint, workspace, library);
        if (name == "piece.update") {
            auto after = args.contains("base_version") ? blueprint : blueprint::Blueprint{};
            return update_workspace_piece(args, workspace, library, after, {});
        }
        if (name == "piece.remove") return piece_remove(args, blueprint, workspace, library, retained_by_history);
    } catch (const std::exception& e) {
        return CommandOutput::fail(
            fail(caliper_codes::kPieceInternal, std::string("The piece command failed: ") + e.what()));
    }
    return CommandOutput::fail(fail(caliper_codes::kCommandUnknown, name + " is not a piece command."));
}

}  // namespace caliper_builder
