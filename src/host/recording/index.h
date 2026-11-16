#pragma once
// index.h: Caliper's timeline and keyframe index of one segment
// (design/recordings.md, "The timeline and keyframe index"), and its encoding
// as the data of an MCAP attachment of the media type
// application/vnd.caliper.index:
//
//   "CALIDXZ1", the raw length as a u64, then the raw index compressed with zstd.
//   The raw index: "CALIDX01", the header's length as a u32 and a u32 of zero,
//   the JSON header, then each column in the header's order, every part padded
//   with zeros to a multiple of 8. A column marked "delta" holds the
//   differences of its values (wrapping, the first value as it is), and every
//   column is byte-shuffled: all first bytes of its values, then all second
//   bytes, and so on.
//
// The header (canonical JSON): "version" 1; "kind" "final" or "delta";
// "segment"; "uid"; "timelines"; "first_entry" (the item number after which
// it starts); "first_chunk" and "chunks"; "entries"; "channels" and
// "entities", the definitions it adds; "transforms"; "keyframes" and "keys";
// "columns", a list of {"name", "type", "count", "delta"}.
//
// A final index covers the whole segment; a delta covers what was committed
// since the previous delta. decode_index() checks the layout and every
// reference inside the index; the segment reader checks it against the file.
#include "recording/frame_info.h"
#include "recording/mcap.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace caliper_rec {

constexpr const char* kIndexMediaType = "application/vnd.caliper.index";
constexpr const char* kIndexFinalName = "caliper.index";
constexpr const char* kIndexDeltaName = "caliper.index.delta";
constexpr const char* kMessageEncoding = "caliper.wire3";
constexpr const char* kProfile = "caliper";

// A channel as the recorder maps it (design/recordings.md, "The file").
struct ChannelDef {
    uint16_t id = 0;
    std::string topic;
    std::string kind;            // heatmap, image, points, series, histogram, bars, scene, text, session
    std::string role;            // view, scene_control, scene_part, session
    std::string view;            // the view or scene; empty for the session's channels
    std::string path, part;      // scene_part
    uint16_t scene_channel = 0;  // scene_part: the id of its scene's channel
    std::string schema_name() const { return "caliper.wire3." + kind; }
    // The MCAP record, with the metadata keys of the design in a fixed order.
    mcap::Channel to_mcap(uint16_t schema_id) const;
    // From an MCAP channel and its schema's name; false for a channel that is not Caliper's.
    static bool from_mcap(const mcap::Channel& c, const std::string& schema_name, ChannelDef* out, std::string* err);
    bool operator==(const ChannelDef& o) const {
        return id == o.id && topic == o.topic && kind == o.kind && role == o.role && view == o.view &&
               path == o.path && part == o.part && scene_channel == o.scene_channel;
    }
};

// The schema record of a kind: name caliper.wire3.<kind>, encoding caliper.wire3,
// and a short JSON that names the protocol and the frame layout.
mcap::Schema schema_for_kind(const std::string& kind, uint16_t id);

struct Entry {
    uint64_t item = 0;          // the arrival number in the recording
    uint32_t chunk = 0;         // its chunk within the segment
    uint32_t offset = 0;        // the frame's offset in the chunk's uncompressed records
    uint32_t len = 0;           // the frame's bytes
    uint16_t channel = 0;
    uint16_t type = 0;          // the message type
    uint16_t flags = 0;         // ItemFlag
    uint32_t ordinal = 0;       // the MCAP sequence: the item's number on its channel
    int32_t entity = -1;        // scenes: the entity of an update or a clear
    uint32_t clear_mask = 0;    // SCENE_CLEAR: the parts it clears
    int64_t stamp[kMaxTimelines];
    Entry() {
        for (auto& s : stamp) s = kStampAbsent;
    }
    bool operator==(const Entry& o) const;
};

struct EntityDef {
    uint32_t id = 0;            // recording-wide
    uint16_t scene_channel = 0;
    std::string path;
    bool operator==(const EntityDef& o) const {
        return id == o.id && scene_channel == o.scene_channel && path == o.path;
    }
};

struct TransformRef {           // one entity that one SCENE_TRANSFORMS moves
    uint64_t item = 0;
    uint32_t entity = 0;
    bool operator==(const TransformRef& o) const { return item == o.item && entity == o.entity; }
};

enum class KeyKind : uint8_t {
    kPart = 0,                  // id: an entity part's channel; ordinal on that channel
    kTransforms = 1,            // id: an entity; ordinal of its SCENE_TRANSFORMS on the scene's channel
    kClasses = 2,               // id: the scene's channel; ordinal of its SCENE_CLASSES
};

struct KeyframeKey {
    KeyKind kind = KeyKind::kPart;
    uint32_t id = 0;
    uint32_t ordinal = 0;
    bool operator==(const KeyframeKey& o) const { return kind == o.kind && id == o.id && ordinal == o.ordinal; }
};

struct Keyframe {
    uint16_t scene_channel = 0;
    uint64_t after_item = 0;    // the scene's state after this item, in arrival order
    int64_t stamp[kMaxTimelines];   // per timeline, the newest stamp among the scene's stamped items so far
    std::vector<KeyframeKey> keys;  // the stamped state: parts, entity transforms, the class table
    Keyframe() {
        for (auto& s : stamp) s = kStampAbsent;
    }
    bool operator==(const Keyframe& o) const;
};

struct SegmentIndex {
    bool final = false;
    uint32_t segment = 0;
    std::string uid;
    std::vector<TimelineDecl> timelines;
    uint64_t first_entry = 0;               // the item number it starts at
    uint32_t first_chunk = 0;
    std::vector<uint64_t> chunk_offsets;    // of the chunk records it covers, in the segment file
    std::vector<ChannelDef> channels;       // the definitions it adds
    std::vector<Entry> entries;
    std::vector<EntityDef> entities;        // the entities it adds
    std::vector<TransformRef> transforms;
    std::vector<Keyframe> keyframes;
};

struct IndexLimits {
    uint64_t memory_budget = 1ull << 30;    // the raw index may not exceed it
};

bool encode_index(const SegmentIndex& idx, std::vector<uint8_t>* out, std::string* err);
bool decode_index(const uint8_t* data, size_t n, const IndexLimits& limits, SegmentIndex* out, std::string* err);

}  // namespace caliper_rec
