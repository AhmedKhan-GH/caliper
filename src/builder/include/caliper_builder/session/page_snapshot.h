#pragma once
// The snapshot of the session that the browser's instrument page draws from (the command
// page.snapshot; design: Browser Session Control, PR 1). The app's blueprint runtime, compiled into
// the browser module, draws the instrument that is open in the app from it, through a mirror of the
// session (src/host/blueprint_runtime/blueprint_mirror.h). It has two parts, each with its own
// version, and a page that sends the versions it holds gets only the parts that changed:
//   - the blueprint part: the open blueprint and the workspace pieces that its programs pin, which
//     change only when the blueprint or a piece changes;
//   - the frame part: everything that the runtime reads in a frame, complete in each answer: the
//     data of every panel (panel_snapshot.h), the values of the states and controls, the last pick
//     of each panel, the cursor and the kept steps, the published resources at the cursor, the kept
//     values that bound texts read, the run's state and progress, what the loading surfaces read, and
//     the panels' notices.
//
//   {"instrument", "open_in_app", "blueprint_version", "frame_version",
//    "blueprint"?: {"text", "pieces": [{"name", "version", "manifest", "files": {"<file>": text}, "error"?}]},
//    "frame"?: {"catalog_revision", "panels": [panel], "states": {id: value}, "controls": {id: value},
//               "picks": {panel: pick}, "run": "<run>", "cursor": cursor, "page_step"?: step | null,
//               "kept_steps": [[first, stride, count]],
//               "resources": [{"key", "first", "last", "versions", "keep", "stride", "bytes",
//                              "fields": [{"name", "type", "offset"}], "at"?: version}],
//               "kept_values": [{"source", "step", "tensor"}], "run_state": state | null,
//               "progress": progress | null, "load": {"state", "shaders": [done, total] | null},
//               "notices": {panel: {"command", "code", "message", "where"}}}}
//
// Everything here is written field by field and read back to the same values. Nothing here throws.
#include <caliper_builder/load_stage.h>
#include <caliper_builder/loaders/tensor.h>
#include <caliper_builder/session/history.h>
#include <caliper_builder/session/panel_data.h>
#include <caliper_builder/session/resolve.h>
#include <caliper_builder/session/run_control.h>
#include <caliper_builder/session/values.h>

#include <nlohmann/json.hpp>

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace caliper_builder {

// A workspace piece authorized for the viewer (piece_library.h, workspace_piece_from_files()).
struct SnapshotPiece {
    std::string name;
    std::uint32_t version = 1;
    std::string manifest;
    std::map<std::string, std::string> files;
    // The folder, pin or provenance refusal. The text fields are empty, and the page's memory form
    // answers the same error.
    Error error;
};

// What one published resource keeps, and its newest version at or before the cursor.
struct SnapshotResource {
    KeptResource kept;
    std::optional<ResourceVersion> at;
};

// A source's newest kept value at or before the cursor, for the bound texts that read it.
struct SnapshotKeptValue {
    std::string source;
    std::int64_t step = 0;
    TensorData value;
};

// The refusal of the last command that a piece of a panel sent, as the app's panel shows it.
struct SnapshotNotice {
    std::string command;
    Error error;
};

struct PageFrame {
    std::uint64_t catalog_revision = 0;
    // Every panel of the blueprint, in its order. Shared, because the session keeps the data of a
    // panel whose generation did not change for the next snapshot.
    std::vector<std::shared_ptr<const PanelData>> panels;
    // The decoded UI audio descriptions, by panel and slot. The corresponding tensor has no samples.
    std::map<std::string, PanelAudioSources> audio_sources;
    std::map<std::string, nlohmann::json> states;     // each state variable's value
    std::map<std::string, nlohmann::json> controls;   // each control's value, for those that hold one
    std::map<std::string, PickFields> picks;          // each panel's last pick
    std::string run;
    std::string workspace_generation;    // optional display identity, stable for the session
    CursorState cursor;                    // the app's cursor
    // The requested page cursor. A step holds the page. Explicit live uses page_live and
    // travels as a null page_step. Without an override, the frame uses the app cursor.
    std::optional<std::int64_t> page_step;
    bool page_live = false;
    std::vector<std::int64_t> kept_steps;
    std::vector<SnapshotResource> resources;
    std::vector<SnapshotKeptValue> kept_values;
    std::optional<RunState> run_state;   // absent without a run control
    nlohmann::json progress;             // RunControl::progress_state(), null when none
    // What the loading surfaces of the app's page read besides run_state (src/host/pages/project_loading.h):
    // the state of the run that the page waits for (the attached run's state, or without one the state of
    // the session's run in the runner's list), and while the attached script compiles the blueprint's
    // programs, how many of them it compiled (program_compile_units()).
    std::string load_state;
    std::optional<caliper::LoadUnits> load_shaders;
    std::map<std::string, SnapshotNotice> notices;
};

struct PageSnapshot {
    std::string instrument;
    bool open_in_app = false;
    std::string blueprint_version;
    std::string frame_version;
    // The blueprint part: present when the page's version differs.
    std::optional<std::string> blueprint_text;   // blueprint::to_snapshot_text()
    std::vector<SnapshotPiece> pieces;
    // The frame part: present when the page's version differs.
    std::optional<PageFrame> frame;
};

nlohmann::json page_snapshot_json(const PageSnapshot& snapshot);

// The PageSnapshot that page_snapshot_json() wrote; `why` names the first field that does not decode.
struct PageSnapshotDecode {
    PageSnapshot snapshot;
    std::string why;
    bool ok() const { return why.empty(); }
};
PageSnapshotDecode page_snapshot_from_json(const nlohmann::json& value);

// The blueprint part's pieces, as page_snapshot_json() writes them under blueprint.pieces.
nlohmann::json snapshot_pieces_json(const std::vector<SnapshotPiece>& pieces);

// The parts of a snapshot written field by field, for their own tests.
nlohmann::json pick_snapshot_json(const PickFields& pick);
bool pick_from_snapshot_json(const nlohmann::json& value, PickFields* out, std::string* why);
nlohmann::json run_state_snapshot_json(const RunState& state);
bool run_state_from_snapshot_json(const nlohmann::json& value, RunState* out, std::string* why);

}  // namespace caliper_builder
