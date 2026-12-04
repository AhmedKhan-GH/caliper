#pragma once
// caliper_builder::programs: names, files, imports, hash, composition and
// checks of pieces (design/programmable-graphics.md, Pieces, Imports, Hash,
// Prelude, Generated Header and Sandbox).
//
// A piece's WGSL declares no binding. The composer writes every binding of
// both halves from the manifest, so that the app, the script and the browser
// module bind the same names at the same places without the compiler's
// reflection; the browser has none. A piece imports lib modules by name and
// version (imports = ["colormap@1"]) and calls their items as
// colormap::magma. Resolution checks each such name against the imported
// modules, rewrites "::" to "__" (the same length, thus every line and column
// of the author's files stays) and puts the modules' text before the piece's
// own. A lib module declares its items with the prefix <module>__ already, and
// a piece may not declare a name with "__", so that nothing collides.
//
// A composed module is, in this order: the draw prelude (draw half only), the
// generated header, the imported lib modules, common.wgsl and the half's own
// file. Its segments map a compiler message's line back to the file that
// holds it, with the column unchanged.
//
// pieces.cpp needs only the standard library and blueprint/piece.h, because the
// browser module compiles it beside the app and the script's native module.
// The functions are defined in src/builder/programs/: pieces.cpp (names,
// paths, imports, hash, the source check and places), piece_checks.cpp
// (layouts and the checks of the manifest, the WebGPU limits and the
// bindings), compose_derive.cpp, compose_draw.cpp and piece_reflection.cpp.
// A composer or the reflection check answers program.not_built until its
// part is built. Nothing here throws. Every function is safe from any thread.
#include <caliper_builder/programs/reflection.h>
#include <caliper_builder/blueprint/piece.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "../../../../caliper_codes.gen.h"

namespace caliper_builder::programs {

// ---- codes (design/programmable-graphics.md, Check Codes and Host Errors)
// A part of programmable graphics that this build does not have yet.
inline constexpr const char* kProgramNotBuilt = caliper_codes::kProgramNotBuilt;
// Pieces: names, files, sources and pins.
inline constexpr const char* kPieceBadName = caliper_codes::kPieceBadName;             // a name or version outside its form
inline constexpr const char* kPieceBadManifest = caliper_codes::kPieceBadManifest;     // a key, count or value of piece.toml
inline constexpr const char* kPieceBadPath = caliper_codes::kPieceBadPath;             // a file outside its folder, a link, or another name
inline constexpr const char* kPieceUnknownImport = caliper_codes::kPieceUnknownImport; // no such lib module, or m::item names none
inline constexpr const char* kPieceNotFound = caliper_codes::kPieceNotFound;           // a command names no such piece
inline constexpr const char* kPieceMissing = caliper_codes::kPieceMissing;              // a program pins a piece that its source lacks
inline constexpr const char* kPieceHashMismatch = caliper_codes::kPieceHashMismatch;   // the pinned hash differs from the piece's
inline constexpr const char* kPieceExists = caliper_codes::kPieceExists;                // that name and version exist in the workspace
inline constexpr const char* kPieceReadOnly = caliper_codes::kPieceReadOnly;           // a library piece
inline constexpr const char* kPieceInUse = caliper_codes::kPieceInUse;                 // the open blueprint pins that version
inline constexpr const char* kPieceBadBinding = caliper_codes::kPieceBadBinding;       // an input unbound, or bound to another dtype, rank or layout
inline constexpr const char* kPieceCycle = caliper_codes::kPieceCycle;                  // buffer inputs of programs form a cycle
// The manifest and the sources; the editor, the script and the browser give them.
inline constexpr const char* kProgramFormMixed = caliper_codes::kProgramFormMixed;             // keys of the one-pass form and a pin
inline constexpr const char* kProgramBadResource = caliper_codes::kProgramBadResource;         // kind, count, size or a duplicate id
inline constexpr const char* kProgramBadLayout = caliper_codes::kProgramBadLayout;             // a field's name or type, or a stride
inline constexpr const char* kProgramUnknownResource = caliper_codes::kProgramUnknownResource; // a pass, a pick or a text names none
inline constexpr const char* kProgramBadPass = caliper_codes::kProgramBadPass;                 // a pass's kind, entry, target or values
inline constexpr const char* kProgramTargetCycle = caliper_codes::kProgramTargetCycle;         // a pass reads its own target, or before a write
inline constexpr const char* kProgramBadPick = caliper_codes::kProgramBadPick;                 // the item map names no field or no pick pass
inline constexpr const char* kProgramBadText = caliper_codes::kProgramBadText;                 // the text table's anchors or strings
inline constexpr const char* kProgramCameraConflict = caliper_codes::kProgramCameraConflict;   // two programs of a panel select two cameras
inline constexpr const char* kProgramBindingNotAllowed = caliper_codes::kProgramBindingNotAllowed;  // a file declares @group or @binding
inline constexpr const char* kProgramReservedName = caliper_codes::kProgramReservedName;       // a caliper_ or Caliper name, or a name with "__"
inline constexpr const char* kProgramEntryStage = caliper_codes::kProgramEntryStage;           // an entry point of the wrong stage, or none
inline constexpr const char* kProgramInterfaceMismatch = caliper_codes::kProgramInterfaceMismatch;  // stage interfaces, or a fragment's outputs and its target, disagree
inline constexpr const char* kProgramOverWebLimits = caliper_codes::kProgramOverWebLimits;    // over a default limit of WebGPU
inline constexpr const char* kProgramWorkgroupMemory = caliper_codes::kProgramWorkgroupMemory; // a compute entry uses var<workgroup>
// The hosts' codes.
inline constexpr const char* kProgramResourcesUnavailable = caliper_codes::kProgramResourcesUnavailable;  // no capability "resources"
inline constexpr const char* kProgramResourceTooLarge = caliper_codes::kProgramResourceTooLarge;        // a version over its bytes
inline constexpr const char* kProgramDrawOverTime = caliper_codes::kProgramDrawOverTime;      // over frame_ms for 30 frames in a row, or heavy or late frames of a workspace or inline piece
inline constexpr const char* kProgramDrawTimeout = caliper_codes::kProgramDrawTimeout;         // a late frame the driver ended, or a frame of a workspace or inline piece past the hang guard
inline constexpr const char* kProgramDrawOverMemory = caliper_codes::kProgramDrawOverMemory;  // over draw.memory_mb
inline constexpr const char* kProgramBrowserRefused = caliper_codes::kProgramBrowserRefused;   // WebGPU refused a module or a pipeline
// UI pieces (ui.luau): static check and runtime limits.
inline constexpr const char* kPieceUiParseError = caliper_codes::kPieceUiParseError;           // Luau syntax or compile error, source over 256 KiB, or forbidden directive
inline constexpr const char* kPieceUiTypeError = caliper_codes::kPieceUiTypeError;             // Luau strict static type-check error
inline constexpr const char* kPieceUiCheckTimeout = caliper_codes::kPieceUiCheckTimeout;       // Luau static type check exceeded its time limit
inline constexpr const char* kPieceUiLintEmptyPanel = caliper_codes::kPieceUiLintEmptyPanel;   // UI script renders no widgets, plots, canvas primitives, or scene geometry
inline constexpr const char* kPieceUiLintUnreadableText = caliper_codes::kPieceUiLintUnreadableText;  // explicit text font size outside the readable [9.0, 72.0] px range
inline constexpr const char* kPieceUiLintStockChartStack = caliper_codes::kPieceUiLintStockChartStack;  // more than 2 simultaneous stock ImPlot charts without custom geometry
inline constexpr const char* kPieceUiLintButtonPanel = caliper_codes::kPieceUiLintButtonPanel;  // discrete run-control button deck, fader bank without a view, or looped button grid without geometry
inline constexpr const char* kPieceUiLintDiscreteFilterTable = caliper_codes::kPieceUiLintDiscreteFilterTable;  // table paired with discrete selection without a geometric view or continuous control
inline constexpr const char* kPieceUiLintRawColor = caliper_codes::kPieceUiLintRawColor;  // A UI piece uses a constant color instead of a theme token.
inline constexpr const char* kPieceUiLintRawSpacing = caliper_codes::kPieceUiLintRawSpacing;  // A UI piece uses a pixel constant instead of a spacing token.
inline constexpr const char* kPieceUiLintManualDrag = caliper_codes::kPieceUiLintManualDrag;  // A UI piece keeps handle or region capture state instead of a host gesture.
inline constexpr const char* kPieceUiLintBakedData = caliper_codes::kPieceUiLintBakedData;  // table literal embeds more than 128 numeric constants instead of reading live tensors or calling run.eval
inline constexpr const char* kPieceUiLintTextClipped = caliper_codes::kPieceUiLintTextClipped;  // rendered text in a UI panel extends past its active clip rectangle beyond the antialiasing tolerance
inline constexpr const char* kPieceUiLintTextOverlap = caliper_codes::kPieceUiLintTextOverlap;  // two distinct rendered text items in a UI panel collide with overlapping bounding boxes
inline constexpr const char* kPieceUiLintHeapGrowth = caliper_codes::kPieceUiLintHeapGrowth;  // sustained post-GC heap growth across settle frames
inline constexpr const char* kPieceUiLintSlowFrame = caliper_codes::kPieceUiLintSlowFrame;      // rendered UI panel or control frame exceeded its 16 ms quality budget below the 100 ms runaway guard
inline constexpr const char* kProgramUiError = caliper_codes::kProgramUiError;                 // runtime Luau error or missing draw export
inline constexpr const char* kProgramUiOverMemory = caliper_codes::kProgramUiOverMemory;       // Luau VM heap allocation exceeded its memory limit
inline constexpr const char* kProgramUiOverSteps = caliper_codes::kProgramUiOverSteps;         // UI piece frame exceeded its step limit
inline constexpr const char* kProgramUiOverTime = caliper_codes::kProgramUiOverTime;           // UI piece frame exceeded its frame_ms watchdog
inline constexpr const char* kProgramUiOverLimits = caliper_codes::kProgramUiOverLimits;       // UI piece frame exceeded widget, plot-point or command cap

// ---- bind groups of a composed module (design/programmable-graphics.md, Generated Header)
inline constexpr std::uint32_t kPreludeVersion = 1;
inline constexpr std::uint32_t kGroupPrelude = 0;    // draw: the prelude and params; derive: caliper, params, shapes
inline constexpr std::uint32_t kGroupInputs = 1;     // derive: the tensors; draw: counts, resources, buffer inputs
inline constexpr std::uint32_t kGroupResources = 2;  // derive: resources and counters; draw: draw buffers, read targets
// Group 0 of the draw half: the prelude's five bindings, then params.
inline constexpr std::uint32_t kBindingView = 0;        // var<uniform> caliper_view: CaliperView
inline constexpr std::uint32_t kBindingSelection = 1;   // var<storage, read> caliper_selection
inline constexpr std::uint32_t kBindingLinear = 2;      // caliper_linear: sampler
inline constexpr std::uint32_t kBindingNearest = 3;     // caliper_nearest: sampler
inline constexpr std::uint32_t kBindingColormaps = 4;   // caliper_colormaps: texture_2d<f32>
inline constexpr std::uint32_t kBindingParams = 5;      // var<uniform> params: Params, when the piece has params
inline constexpr std::uint32_t kBindingKeyMask = 6;     // pick@2: shared key-space mask
inline constexpr std::uint32_t kViewBytes = 288;        // the size of CaliperView
inline constexpr std::uint32_t kSelectedBytes = 32;     // the size of CaliperSelected
inline constexpr std::uint32_t kMaxSelected = 256;      // entries of caliper_selection

// The text of src/builder/programs/draw_prelude.wgsl, which the build embeds
// here and in the browser module from the same file.
std::string_view draw_prelude();
std::string_view pick_region_source();
// The built-in lib modules, as "<name>@<version>" in order, and the text of
// one (src/builder/programs/library/lib/<name>/<version>.wgsl), empty when
// there is none. A released version never changes.
std::vector<std::string_view> lib_modules();
std::string_view lib_module(std::string_view name_at_version);
// One file of the built-in library (src/builder/programs/library/): its path
// below library/, such as "lib/colormap/1.wgsl" or
// "pieces/points/1/piece.toml", and its text. The build embeds the lib
// modules and the piece.toml and WGSL files of each library piece, in the
// order of their paths; the samples of library pieces are not embedded.
struct LibraryFile {
    std::string_view path;
    std::string_view text;
};
std::vector<LibraryFile> library_files();

// ---- names and paths (design/programmable-graphics.md, Piece Files)
// A piece name is [a-z][a-z0-9_]{0,31} and a version 1 to kVersionMax, so
// that <workspace>/pieces/<name>/<version>/ never leaves pieces/.
Verdict check_piece_name(std::string_view name, std::uint32_t version);
// A file of a piece folder relative to it: piece.toml, one of kPieceFiles, or
// sample/<input>.bin for an input of the manifest. Anything else, an
// absolute path, a "..", a link or a path whose real path leaves the folder
// is piece.bad_path; the caller checks links and real paths on disk.
Verdict check_piece_file(const blueprint::Piece& piece, std::string_view relative_path);

// ---- imports and hash
// The text of one segment of a composed module: its part ("prelude",
// "header", "lib/colormap@1", "common.wgsl", "derive.wgsl" or "draw.wgsl") and
// its first line in the composed text, from 1.
struct Segment {
    std::string part;
    std::uint32_t first_line = 1;
    std::uint32_t lines = 0;
};
// A piece after its imports: the imported modules' text in order, and the
// author's files with "::" rewritten to "__".
struct Resolved {
    Verdict verdict;                         // not ok: an unknown module, or m::item names nothing
    std::vector<std::string> modules;        // "<name>@<version>", in the manifest's order
    std::string lib_text;                    // the modules' texts, one after another
    std::vector<Segment> lib_segments;       // within lib_text
    std::map<std::string, std::string> files;
};
Resolved resolve_imports(const blueprint::Piece& piece);

// Write the manifest with the caller's JSON representation of floating-point fields.
std::string manifest_json(const blueprint::Piece& piece, std::string (*float_text)(double));
// The manifest as RFC 8785 canonical JSON, without `hash` and without the
// files: the bytes that the hash covers, the same on every platform.
std::string canonical_manifest(const blueprint::Piece& piece);
// "sha256:<64 lowercase hex>" over "caliper-piece/1\n", the canonical
// manifest, and for each imported module and then each file of kPieceFiles
// that the piece has, a line "--- <part> <bytes>\n" and its text with LF line
// ends. Sample files are not covered.
std::string piece_hash(const blueprint::Piece& piece);

// ---- layout
struct FieldLayout {
    std::string name;
    std::string type;
    std::uint32_t offset = 0;
    std::uint32_t size = 0;
};
// The bytes of one element after the storage layout rules of WGSL: its
// stride (the struct's size, rounded up to its alignment) and its fields.
struct ElementLayout {
    std::uint32_t stride = 0;
    std::uint32_t align = 0;
    std::vector<FieldLayout> fields;
    // A narrow element (u8 or u16, only as the `element` of a buffer resource or buffer input) packs this
    // many elements into each 4-byte word, the stride of its layout; 1 for every other layout.
    std::uint32_t per_word = 1;
};
// The bytes of `count` elements of a layout: count * stride, or the 4-byte words of narrow elements.
// count is below 2^32 and stride at most 256, thus no product wraps.
inline std::uint64_t layout_bytes(const ElementLayout& l, std::uint32_t count) {
    return l.per_word > 1 ? (std::uint64_t(count) + l.per_word - 1) / l.per_word * 4 : std::uint64_t(count) * l.stride;
}
// A bad field type or a stride over kStrideMax is program.bad_layout. A plain
// element has one field without a name. The narrow elements u8 and u16 have
// the stride 4 of the word that holds them and per_word 4 or 2.
Verdict element_layout(const blueprint::Layout& layout, ElementLayout* out);

// ---- composition
enum class Half { derive, draw };

// A composed module and its segments.
struct Composed {
    Verdict verdict;                         // not ok: nothing was composed
    std::string text;
    std::vector<Segment> segments;
};
// The file, line and column of a composed module's line and column.
struct SourcePlace {
    std::string part;
    std::uint32_t line = 0;
    std::uint32_t column = 0;
};
SourcePlace source_place(const Composed& composed, std::uint32_t line, std::uint32_t column);

// The derive half's module: the generated header (group 0 the frame uniform
// `caliper`, `params` and `shapes`; group 1 the tensor inputs; group 2 the
// resources and their counters), the lib modules, common.wgsl, derive.wgsl.
// A lib module that reads the draw prelude (colormap@1, pick@1, camera@1)
// keeps its segment with every line blank, because the derive half has no
// prelude; a call of it from common.wgsl or derive.wgsl is
// piece.unknown_import.
//
// A tensor input whose dtype names u8 or u16, or several types joined by "|", is typed by its binding: the
// header binds the tensor's bytes as array<u32> under the input's name, declares the constant
// <name>_type (CALIPER_F32, CALIPER_I32, CALIPER_U32, CALIPER_U8 or CALIPER_U16) of the bound type, and
// the accessor <name>_at(i: u32), which returns element i converted to f32 when the dtype names f32, else
// to i32 when it names i32, else as u32, and zero at or past the element count, the field <name>__len of
// `shapes` after the shapes of all tensor inputs. `bound` gives the bound type of such an input by name,
// the first type of its dtype when absent; a bound type that the dtype does not name is piece.bad_binding.
Composed compose_derive(const blueprint::Piece& piece, const Resolved& resolved,
                        const std::map<std::string, std::string>& bound = {});
// The section `common` of PROGRAM split back: its leading lib modules, which
// the app put before common.wgsl in the order of imports, into lib_text and
// lib_segments, and the rest into files["common.wgsl"]. A host that gets the
// resolved text, as the script does, thus composes the module that the app
// composed.
Resolved split_common(std::string_view common);
// The module of one pass of the draw half: the prelude, the generated header
// (group 0 `params`; group 1 the counts, the published resources and the
// buffer inputs, read-only; group 2 the draw buffers, read_write only in a
// compute pass that writes them, and the targets that the pass reads), the
// lib modules, common.wgsl, draw.wgsl.
Composed compose_draw(const blueprint::Piece& piece, const Resolved& resolved, std::size_t pass,
                      bool pick_region = false);

// ---- checks, in the order of Check Order
// 2. The manifest: name and version, the kinds, layouts, counts, sizes and
//    limits, the passes' names and values, the targets' order, the item map,
//    the text table, the params' ranges, the samples, and check_web_limits().
//    The first failure is the verdict, with `where` its key path, such as
//    draw.passes[1].target.
Verdict check_piece_manifest(const blueprint::Piece& piece);
// 4. One file: its size limit (piece.bad_path above it, as Piece Files
//    says), no directive, no @group or @binding, and no declaration of
//    caliper or a caliper_, Caliper or CALIPER_ name or of a name with "__".
Verdict check_piece_source(std::string_view wgsl, std::size_t max_bytes);
// 7. A compiled pass: its entry points and their stages, workgroup sizes, no
//    workgroup memory, the vertex outputs against the fragment inputs, the
//    fragment outputs against the pass's target and pick, and each binding
//    against the header. For the derive half, `reflection` is the module that
//    keeps only the pass's entry point (compile_and_reflect_entry), and it
//    binds at most 8 storage buffers.
Verdict check_piece_reflection(const blueprint::Piece& piece, Half half, std::size_t pass, const Reflection& reflection);
// Part of 2. The default limits of WebGPU that a pass must keep to run in a browser:
//    storage buffers and sampled textures in one stage, bind groups,
//    inter-stage variables, workgroup sizes and buffer binding sizes.
Verdict check_web_limits(const blueprint::Piece& piece);
// An instance's binding of one input: a tensor's dtype and rank, or the
// layout of another program's published buffer.
Verdict check_tensor_binding(const blueprint::PieceInput& input, std::string_view dtype, std::uint32_t rank);
Verdict check_buffer_binding(const blueprint::PieceInput& input, const blueprint::Layout& published);

}  // namespace caliper_builder::programs
