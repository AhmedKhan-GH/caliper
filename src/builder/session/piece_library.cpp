// The built-in library of pieces and the resolution of a piece's pin (piece_library.h). The
// workspace's pieces come through WorkspacePieces; piece_commands.cpp reads the workspace folder.
#include "caliper_codes.gen.h"

#include <caliper_builder/session/piece_library.h>

#include <algorithm>
#include <map>
#include <utility>

namespace caliper_builder {

namespace cp = programs;

namespace {

Error fail(std::string code, std::string message, std::string where = {}) {
    return Error(std::move(code), std::move(message), std::move(where));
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

// ---- the workspace's pieces

std::string workspace_piece_path(const std::string& name, std::uint32_t version) {
    return "pieces/" + name + "/" + std::to_string(version);
}

FoundPiece workspace_piece_from_files(const std::string& name, std::uint32_t version, const std::string& manifest,
                                      const std::function<Error(const char* file, std::string* text)>& read_file) {
    FoundPiece f;
    f.from = blueprint::PieceFrom::workspace;
    if (cp::Verdict v = cp::check_piece_name(name, version); !v.ok()) {
        f.error = fail(v.code, v.message, v.where);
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
                                                  workspace_piece_path(name, version) + ".");
        return f;
    }
    for (const char* file : blueprint::kPieceFiles) {
        std::string text;
        Error e = read_file(file, &text);
        if (e.code == cp::kPieceNotFound) continue;
        if (e) {
            f.error = e;
            return f;
        }
        f.piece.files[file] = std::move(text);
    }
    const std::string hash = cp::piece_hash(f.piece);
    if (!f.piece.hash.empty() && f.piece.hash != hash) {
        f.error = fail(cp::kPieceHashMismatch, "The piece.toml of " + workspace_piece_path(name, version) +
                                                   " gives a hash that differs from its files' hash " + hash +
                                                   "; a saved version never changes.");
        return f;
    }
    f.piece.hash = hash;
    f.path = workspace_piece_path(name, version);
    return f;
}

void MemoryWorkspacePieces::put(const std::string& name, std::uint32_t version, const std::string& manifest,
                                const std::map<std::string, std::string>& files) {
    pieces_[{name, version}] = workspace_piece_from_files(name, version, manifest, [&](const char* file, std::string* text) {
        const auto it = files.find(file);
        if (it == files.end()) return fail(cp::kPieceNotFound, std::string("The piece has no ") + file + ".");
        *text = it->second;
        return Error();
    });
}

void MemoryWorkspacePieces::put_error(const std::string& name, std::uint32_t version, const Error& error) {
    FoundPiece f;
    f.from = blueprint::PieceFrom::workspace;
    f.error = error;
    pieces_[{name, version}] = std::move(f);
}

FoundPiece MemoryWorkspacePieces::find(std::string_view name_view, std::optional<std::uint32_t> version) const {
    const std::string name(name_view);
    auto it = pieces_.end();
    if (version) {
        it = pieces_.find({name, *version});
    } else {
        // The newest version of the name, the last of its keys in the map's order.
        for (auto i = pieces_.lower_bound({name, 0}); i != pieces_.end() && i->first.first == name; ++i) it = i;
    }
    if (it != pieces_.end()) return it->second;
    FoundPiece f;
    f.from = blueprint::PieceFrom::workspace;
    f.error = fail(cp::kPieceNotFound, "The workspace has no piece " + name +
                                           (version ? " version " + std::to_string(*version) : std::string()) + ".");
    return f;
}

// ---- finding and resolving

FoundPiece find_piece(const PieceLibrary& library, const WorkspacePieces& workspace, const blueprint::Blueprint& blueprint,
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
        case blueprint::PieceFrom::workspace:
            return workspace.find(name, version);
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

FoundPiece resolve_pin(const PieceLibrary& library, const WorkspacePieces& workspace, const blueprint::Blueprint& blueprint,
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

FoundPiece resolve_blueprint_pin(const PieceLibrary& library, const WorkspacePieces& workspace, const blueprint::Blueprint& blueprint,
                            const blueprint::PieceRef& pin) {
    if (pin.hash.empty()) {
        FoundPiece f;
        f.error = fail(caliper_codes::kBlueprintMissingKey, pin_without_hash_message(pin), "piece.hash");
        return f;
    }
    return resolve_pin(library, workspace, blueprint, pin);
}

}  // namespace caliper_builder
