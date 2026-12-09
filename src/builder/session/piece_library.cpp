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
