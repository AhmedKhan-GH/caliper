#pragma once
// The resolved data of a panel written field by field, for the browser module, whose copy of the
// app's blueprint runtime draws it (design: Browser Session Control, PR 1). Unlike panel.data
// (panel_data.h), which makes the data compact for a drawing of its own, this form keeps everything
// that PanelData holds: the kind, binding, source and column of each slot, every slot of a list,
// the steps of a window, the cursor fields, the geometry of an operator and the entities of a scene
// panel. The module decodes it into the same PanelData, so that its prepare_panel() and its drawing
// get the same numeric data. Audio samples travel through the audio route. An audio slot keeps
// its binding, source and step and gives the clip description separately. No limit is applied to
// the numeric data here beyond the resolver's own (ResolveLimits).
//
//   panel:  {"panel", "primitive", "generation", "error"?: {"code", "message", "where"},
//            "sources": [{"source", "slot", "state", "step"?, "on_demand"}],
//            "slots": [slot], "entities": [{"path", "error"?, "generation", "slots": [slot]}],
//            "audio_sources"?: {slot: {"source", "slot", "sample_rate", "channels", "frames",
//                                      "duration_s", "step", "generation"}}}
//   slot:   {"slot", "index", "binding", "source", "column", "kind", "generation", "truncated",
//            "live_only", "step"?, "snapshot_step"?, "tensor"?: array, "steps"?: array,
//            "columns": [{"name", "type"}], "values": [cells], "geometry"?: {"<name>": array}}
//   array:  {"dtype", "shape", "base64"}, the elements as little-endian bytes in base64
//
// A cell is JSON as the resolver gives it. A number cell that is not finite has no JSON form, and it
// is written as the catalog spells it ("nan", "inf", "-inf"), as the resolver's own reads do.
// Nothing here throws.
#include <caliper_builder/error.h>
#include <caliper_builder/loaders/tensor.h>
#include <caliper_builder/session/panel_data.h>

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace caliper_builder {

nlohmann::json panel_snapshot_json(const PanelData& data, const PanelAudioSources& audio_sources = {});

// The PanelData that panel_snapshot_json() wrote. `why` names the first field that does not decode,
// such as "slots[2].tensor: the bytes do not match the shape", and is empty when all of it decodes.
struct PanelSnapshotDecode {
    PanelData data;
    PanelAudioSources audio_sources;
    std::string why;
    bool ok() const { return why.empty(); }
};
PanelSnapshotDecode panel_from_snapshot_json(const nlohmann::json& value);

// One array in {"dtype", "shape", "base64"} form. An invalid tensor or an audio tensor gives null.
nlohmann::json tensor_snapshot_json(const TensorData& tensor);
// The tensor of tensor_snapshot_json(); false and `why` when it does not decode.
bool tensor_from_snapshot_json(const nlohmann::json& value, TensorData* out, std::string* why);

// Standard base64 with padding (RFC 4648), as the arrays carry their bytes.
std::string snapshot_base64(const std::uint8_t* data, std::size_t size);
// False on a character outside the alphabet, a wrong length or wrong padding.
bool snapshot_unbase64(std::string_view text, std::vector<std::uint8_t>* out);

}  // namespace caliper_builder
