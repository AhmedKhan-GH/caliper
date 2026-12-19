#pragma once
// The browser's mirror of the app's session (design: Browser Session Control, PR 1): what the app's
// blueprint runtime reads when it draws in the browser module, filled from the snapshots that the page
// receives from the app (page.snapshot, caliper_builder/session/page_snapshot.h).
//
//   - panels(): a BlueprintPanelSource that answers each panel's resolved data from the last frame,
//     with the catalog's revision and each panel's generation as the app gives them, so that the
//     runtime prepares a panel again only when its data changed;
//   - values(): a ValueStore with the app's states, control values and picks;
//   - history(): a StepHistorySource with the app's cursor, kept steps, resources at the cursor and
//     the kept values that bound texts read; it resolves no window, because the app resolves the data;
//   - run(): a RunControl that shows the app's run state and progress and refuses every request;
//   - events(): an EventSink that keeps nothing;
//   - pieces(): the workspace pieces that the blueprint pins, as their folders hold them.
//
// Local first. A pick, a state, a control's value or a cursor move that the person makes in the browser
// applies to the mirror at once and is sent nowhere. The key it changed keeps the browser's value over
// later snapshots, and a request reads the frame at the browser's own cursor when it overrides
// the app cursor. A new blueprint starts the mirror over. A saved instrument that the app does not have
// open comes with its panels' data only, as panel.data reads it. Frame thread only. Nothing here throws.
#include "blueprint_runtime/blueprint_runtime.h"

#include <caliper_builder/session/event.h>
#include <caliper_builder/session/history.h>
#include <caliper_builder/session/page_snapshot.h>
#include <caliper_builder/session/piece_library.h>
#include <caliper_builder/session/run_control.h>
#include <caliper_builder/session/values.h>

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace caliper_host {

class BlueprintMirror {
public:
    BlueprintMirror();
    ~BlueprintMirror();
    BlueprintMirror(const BlueprintMirror&) = delete;
    BlueprintMirror& operator=(const BlueprintMirror&) = delete;

    struct Applied {
        bool blueprint = false;   // a new blueprint: the runtime gets it with set_blueprint()
        bool reload_pieces = false;  // drop cached programs before the next draw
        bool scope = false;       // a different instrument, app state, run or workspace
        bool pending = false;     // retain the last complete view until a new snapshot arrives
        bool stage_workspace = false; // ready for a separate browser draw before replacing this mirror
        bool drop_override = false;
        bool frame = false;       // a new frame
        std::string why;          // why the snapshot was not applied; empty when it was
    };
    // Applies one snapshot. A part that is absent keeps what the mirror has.
    Applied apply(const caliper_builder::PageSnapshot& snapshot, bool defer_workspace = false);

    const std::optional<caliper_builder::blueprint::Blueprint>& blueprint() const { return blueprint_; }
    const std::string& instrument() const { return instrument_; }
    const std::string& workspace_generation() const { return workspace_generation_; }
    bool open_in_app() const { return open_in_app_; }
    // The versions that the next request names as known_blueprint and known_frame.
    const std::string& blueprint_version() const { return blueprint_version_; }
    const std::string& frame_version() const { return frame_version_; }
    // The browser's cursor override for the next request. A held step sends an integer.
    // Explicit live sends null. With neither override, the request follows the app cursor.
    std::optional<std::int64_t> page_step() const;
    bool page_live() const;
    // The refusals that the app's panels show, by panel, from the last frame.
    const std::map<std::string, caliper_builder::SnapshotNotice>& notices() const { return notices_; }
    // What the loading surfaces of the app's page read besides the run, from the last frame
    // (PageFrame::load_state and load_shaders).
    const std::string& load_state() const { return load_state_; }
    const std::optional<caliper::LoadUnits>& load_shaders() const { return load_shaders_; }

    BlueprintPanelSource& panels();
    caliper_builder::ValueStore& values() { return values_; }
    caliper_builder::StepHistorySource& history();
    caliper_builder::RunControl& run();
    caliper_builder::EventSink& events();
    const caliper_builder::MemoryWorkspacePieces& pieces() const { return pieces_; }

    // The keys that the person changed in the browser, which later snapshots leave alone.
    const std::set<caliper_builder::InputKey>& local_keys() const { return local_; }

    struct Parts;

private:
    // The keys whose version moved since the mirror last applied a snapshot: the person's changes.
    void note_local_changes();

    std::unique_ptr<Parts> parts_;
    std::optional<caliper_builder::blueprint::Blueprint> blueprint_;
    std::string instrument_, workspace_generation_;
    bool open_in_app_ = false;
    std::string blueprint_version_, frame_version_;
    std::uint64_t document_id_ = 0;
    caliper_builder::ValueStore values_;
    caliper_builder::MemoryWorkspacePieces pieces_;
    std::map<std::string, caliper_builder::SnapshotNotice> notices_;
    std::string load_state_;
    std::optional<caliper::LoadUnits> load_shaders_;
    std::map<caliper_builder::InputKey, std::uint64_t> applied_versions_;
    std::set<caliper_builder::InputKey> local_;
};

}  // namespace caliper_host
