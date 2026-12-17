#pragma once
// The data of one panel as the browser's blueprint page draws it (the command
// panel.data; design/blueprint-format.md, The browser). The app resolves a panel
// (resolve.h), so the transforms run once, where the data lives, and this
// module makes the resolved data compact and bounded with the bounds of the
// native blueprint runtime (src/host/blueprint_runtime/blueprint_prepare.h), so that a page
// never receives more than a panel can show:
//   - series: one line per y binding, or per row of a rank-2 y tensor (at
//     most 64), as finite (x, y) points without the points a log axis cannot
//     show; a line of more than 8,192 points becomes the min/max envelope of
//     2,048 buckets, as the native runtime and the live series decimate;
//   - heatmap and image: the values sampled at a stride so that no side is
//     longer than 2,048 (an image keeps its aspect with one stride);
//   - points: at most 100,000 points, sampled at a stride, without the points
//     whose position is not finite;
//   - histogram: the counts of its bins, with the native runtime's range and
//     bin rule, so the values themselves never travel;
//   - table: at most 1,000 rows, a text cell cut at 256 characters;
//   - text: the one value it shows.
// Arrays of numbers travel as {"dtype": "f32" | "f64", "shape": [...],
// "base64": "..."}, the little-endian bytes in base64; tables, cells and
// counts as JSON. The page names lines and axes, maps colours, infers class
// labels and formats figures with the same rules as the native runtime.
//
// The version of a panel's data is a short hash of the blueprint's canonical
// JSON, the catalog's revision and the panel's generation (resolve.h), so a
// page that sends the version it has gets "unchanged" without a resolve
// until one of the three changes. Nothing here throws.
#include <caliper_builder/session/resolve.h>
#include <caliper_builder/source_gate.h>
#include <caliper_builder/blueprint/blueprint.h>

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>

namespace caliper_builder {

// The clip description shared by panel.data and page.snapshot. The browser reads its samples
// through the audio route.
struct PanelAudioSource {
    std::string source;
    std::string slot;
    std::uint32_t sample_rate = 0;
    std::uint32_t channels = 0;
    std::uint64_t frames = 0;
    double duration_s = 0;
    std::optional<std::int64_t> step;
    std::uint64_t generation = 0;
};
using PanelAudioSources = std::map<std::string, PanelAudioSource>;

inline std::optional<PanelAudioSource> describe_panel_audio_source(const SlotData& slot) {
    const TensorData& tensor = slot.tensor;
    const auto sample_rate = tensor.sample_rate_hz();
    if (slot.index != 0 || slot.kind != SlotData::Kind::tensor || !tensor.valid() ||
        sample_rate == 0 || tensor.dtype() != DType::f32 || tensor.rank() != 2 ||
        tensor.shape()[0] < 1 || (tensor.shape()[1] != 1 && tensor.shape()[1] != 2))
        return std::nullopt;
    const auto frames = static_cast<std::uint64_t>(tensor.shape()[0]);
    return PanelAudioSource{slot.source.empty() ? slot.slot : slot.source, slot.slot, sample_rate,
                            static_cast<std::uint32_t>(tensor.shape()[1]), frames,
                            static_cast<double>(frames) / sample_rate,
                            slot.step ? slot.step : slot.snapshot_step, slot.generation};
}

inline nlohmann::json panel_audio_source_json(const PanelAudioSource& source) {
    return {{"source", source.source}, {"slot", source.slot}, {"sample_rate", source.sample_rate},
            {"channels", source.channels}, {"frames", source.frames}, {"duration_s", source.duration_s},
            {"step", source.step ? nlohmann::json(*source.step) : nlohmann::json()},
            {"generation", source.generation}};
}

// The native blueprint runtime's bounds (PrepareLimits in blueprint_prepare.h).
struct PanelDataLimits {
    std::size_t series_raw_max = 8192;   // a line longer than this is decimated
    std::size_t series_buckets = 2048;   // into this many buckets
    std::size_t series_rows = 64;        // lines of one rank-2 y tensor
    std::int64_t max_texture_side = 2048;
    std::size_t max_points = 100000;
    std::size_t max_table_rows = 1000;
    std::size_t max_cell_chars = 256;
};

// The version of the data of panel `panel_id` under `blueprint`, from the
// catalog's revision and the panel's generation: 16 hex digits.
std::string panel_data_version(const blueprint::Blueprint& blueprint, const std::string& panel_id, std::uint64_t catalog_revision,
                               std::uint64_t generation);

// The result of panel.data for resolved data: {"panel", "primitive",
// "version", "unchanged": false, "error", "state", "bounds", "data"}.
// `error` is the resolver's error, `state` a state of the data
// ({"kind": "empty" | "mismatch", "detail"}), and `data` the primitive's
// data, null with either.
// `run` is the phase of the run that supplies the sources (source_gate.h), so that a source without data says
// whether a run is attached.
nlohmann::json panel_data_result(const blueprint::Blueprint& blueprint, const PanelData& data, std::uint64_t catalog_revision,
                                 const PanelDataLimits& limits = {}, caliper::RunPhase run = caliper::RunPhase::none);

// The entities of a scene panel (design/instrument-interface.md, Scene
// Entities): panel_data_result() calls it for a scene panel with entities
// and it adds their arrays and states to the panel's `data` object.
// Defined in panel_data_scene.cpp.
void encode_scene_entities(const blueprint::Panel& panel, const PanelData& data, const PanelDataLimits& limits,
                           nlohmann::json* out);

// The result of panel.data when the caller has `version` already.
nlohmann::json panel_data_unchanged(const blueprint::Blueprint& blueprint, const std::string& panel_id, const std::string& version);

// ---- The viewer's programs and controls (panel_data_viewer.cpp) ----------
//
// The browser's blueprint page draws the instances of pieces on a scene panel with
// its WebAssembly views, and shows each control of the layout with its
// state, from panel.data alone: the viewer token opens no stream and runs no
// command that changes anything (design/command-layer.md, Origins).

class PieceLibrary;
class ValueStore;
class StepHistory;
struct CursorState;
class RunControl;

// What the viewer's answers read. `values` and `history` are the session's
// for its open blueprint, null for a saved blueprint that is not open.
struct ViewerInputs {
    const PieceLibrary* library = nullptr;
    std::string workspace;
    const ValueStore* values = nullptr;
    const StepHistory* history = nullptr;
    std::optional<bool> run_attached;
    // The state word of run.state while a script is attached; the page sends it to UI pieces as ctx.run_state.
    std::optional<std::string> run_state;
    const CursorState* requested_cursor = nullptr;
    CursorState cursor() const;
};

// At most this many programs of one panel, and this many bytes of resources
// in one answer, within the resource history budget.
inline constexpr std::size_t kViewerProgramsMax = 64;
inline constexpr std::uint64_t kViewerResourceBytesMax = blueprint::piece_limits::kPublishedBytesMax;

// The instances of pieces whose draw half targets the scene panel
// `panel_id`, in the blueprint's order: each {"id", "title", "piece": {name,
// version, from}, "state", "error", "instance", "params", "resources"}. The
// state is "ready" with `instance`, the instance form of PROGRAM set as the
// app sends it to a script ({op "set", id, piece {name, version, hash},
// manifest, bind, params, panel, segments, common, derive, draw}) with the
// params' values of now, and the newest kept version of each published
// resource at the session's cursor ({resource, step, count, stride, width,
// height, base64}). A program of a foreign blueprint whose hash nobody reviewed is
// "review", and a missing piece, another hash than the pin's or imports that
// do not resolve "refused", each with `error` and without files. The piece
// comes from the library, this workspace or the blueprint by the pin's name and
// version only. `digest` gets 16 hex digits that change when anything the
// page feeds its module changes.
nlohmann::json viewer_programs(const blueprint::Blueprint& blueprint, const std::string& panel_id, const ViewerInputs& in,
                               std::string* digest);

// The UI piece instance targeting a `ui` panel `panel_id`, or null when none
// targets it: {"id", "title", "piece": {name, version, from, hash}, "state",
// "error", "frame_ms", "params", "source"}. Checks the pin hash, foreign
// blueprint review status, and [ui] + ui.luau presence before exposing source.
nlohmann::json viewer_ui_piece(const blueprint::Blueprint& blueprint, const std::string& panel_id, const ViewerInputs& in,
                               std::string* digest);

// The result of panel.data for a control `control` of the layout: primitive
// "control" and `data` {"id", "kind", "title", "bind", "value", "text",
// "enabled", "why", and "min", "max", "choices" when the control has them}:
// the state the app's control shows (a toggle of intervene:<point> is on
// while the run has an ablation of the point that has not ended, with the
// app's text), `enabled` false and `why` the reason a viewer cannot change
// it. `run` is the session's run control, null without one.
nlohmann::json control_data_result(const blueprint::Blueprint& blueprint, const blueprint::Control& control, const ViewerInputs& in,
                                   RunControl* run, const std::string& version);

}  // namespace caliper_builder
