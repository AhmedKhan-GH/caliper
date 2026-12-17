#pragma once
// The built-in library of pieces and the resolution of a piece's pin (piece_commands.h has the
// piece commands and the reads of the workspace folder, design/programmable-graphics.md: Piece
// Sources, Versions and Pins). The workspace's pieces come through WorkspacePieces, so that a host
// without the workspace folder can resolve pins too. Nothing here throws, and every function is
// safe from any thread. piece_library.cpp defines them.
#include <caliper_builder/error.h>
#include <caliper_builder/programs/pieces.h>
#include <caliper_builder/blueprint/blueprint.h>

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace caliper_builder {

// The pieces of the built-in library, read once from the embedded files of
// programs::library_files(). A test builds one from its own files.
class PieceLibrary {
public:
    explicit PieceLibrary(const std::vector<programs::LibraryFile>& files);
    // The library that this build embeds.
    static const PieceLibrary& builtin();
    // Every piece, by name and then version.
    const std::vector<blueprint::Piece>& pieces() const { return pieces_; }
    // The piece of that name at `version`, or its newest version; null when none.
    const blueprint::Piece* find(std::string_view name, std::optional<std::uint32_t> version) const;
    // The embedded files, for caliper-mcp's resources: path below library/ and text.
    const std::vector<programs::LibraryFile>& files() const { return files_; }

private:
    std::vector<programs::LibraryFile> files_;
    std::vector<blueprint::Piece> pieces_;
};

// A piece that a source holds.
struct FoundPiece {
    Error error;                                  // empty code: found
    blueprint::Piece piece;                            // with its hash computed
    blueprint::PieceFrom from = blueprint::PieceFrom::library;
    std::string path;                             // "pieces/<name>/<version>" in the workspace,
                                                  // "caliper://library/pieces/<name>/<version>/" in the
                                                  // library, empty for an inline piece
};

// Where a pin of the workspace finds its piece. The app's form reads the workspace folder
// (WorkspaceFolderPieces, piece_commands.h); a host without the folder can hold the pieces.
class WorkspacePieces {
public:
    virtual ~WorkspacePieces() = default;
    // The piece `name` at `version`, or its newest version when version is absent:
    // piece.bad_path, piece.bad_manifest or piece.not_found.
    virtual FoundPiece find(std::string_view name, std::optional<std::uint32_t> version) const = 0;
};

// Where a saved version lives in the workspace folder: "pieces/<name>/<version>".
std::string workspace_piece_path(const std::string& name, std::uint32_t version);

// A saved version of the workspace from what its folder holds: the text of its piece.toml, and
// each file of blueprint::kPieceFiles through `read_file`, which gives its text, piece.not_found for
// a file that the version lacks, or another error, which stops the read. piece.bad_name for a name
// or version that check_piece_name refuses, piece.bad_manifest when the manifest does not decode or
// names another piece or version, and piece.hash_mismatch when the hash that it gives differs from
// the hash of its files. Otherwise the piece with its hash and its path. The folder form reads the
// files and the memory form holds them, and both make the piece here.
FoundPiece workspace_piece_from_files(const std::string& name, std::uint32_t version, const std::string& manifest,
                                      const std::function<Error(const char* file, std::string* text)>& read_file);

// The pieces of a workspace held in memory, for a host without the workspace folder (the browser
// module, which receives them with the page's snapshot). find() answers as WorkspaceFolderPieces
// does: the newest version when `version` is absent, piece.not_found when the workspace lacks the
// piece, and the errors of workspace_piece_from_files() for a version that was put.
class MemoryWorkspacePieces final : public WorkspacePieces {
public:
    // A saved version as its folder holds it. It replaces a version of the same name and number.
    void put(const std::string& name, std::uint32_t version, const std::string& manifest,
             const std::map<std::string, std::string>& files);
    // A saved version whose folder the host could not read: find() answers its error, as the folder
    // form answers it.
    void put_error(const std::string& name, std::uint32_t version, const Error& error);
    void clear() { pieces_.clear(); }
    std::size_t size() const { return pieces_.size(); }
    FoundPiece find(std::string_view name, std::optional<std::uint32_t> version) const override;

private:
    // Each version as workspace_piece_from_files() made it when it was put.
    std::map<std::pair<std::string, std::uint32_t>, FoundPiece> pieces_;
};

// The piece `name` of `from` at `version`, or its newest version when
// version is absent: piece.bad_name, piece.bad_path, piece.bad_manifest or
// piece.not_found.
FoundPiece find_piece(const PieceLibrary& library, const WorkspacePieces& workspace, const blueprint::Blueprint& blueprint,
                      blueprint::PieceFrom from, std::string_view name, std::optional<std::uint32_t> version);

// The piece that a pin names. piece.missing when its source lacks it,
// piece.hash_mismatch when the pin has a hash and the piece's differs, and
// for an inline piece also when the piece's own `hash` differs from its
// text. A pin without a hash takes any hash of its name and version.
FoundPiece resolve_pin(const PieceLibrary& library, const WorkspacePieces& workspace, const blueprint::Blueprint& blueprint,
                       const blueprint::PieceRef& pin);

// The piece that a pin of an open blueprint names, for the hosts that run it. A
// pin needs its hash: the editor writes it only into the pins of
// program.create and program.patch, thus a pin without one in a blueprint file is
// blueprint.missing_key at piece.hash, not piece.hash_mismatch. Otherwise as
// resolve_pin().
FoundPiece resolve_blueprint_pin(const PieceLibrary& library, const WorkspacePieces& workspace, const blueprint::Blueprint& blueprint,
                            const blueprint::PieceRef& pin);
// The message of blueprint.missing_key for a pin without a hash.
std::string pin_without_hash_message(const blueprint::PieceRef& pin);

}  // namespace caliper_builder
