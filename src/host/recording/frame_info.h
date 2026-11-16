#pragma once
// frame_info.h: what a recording needs to know of one frame of wire protocol
// 3.2, and the only place in src/host/recording that reads a message's keys.
//
// The recorder stores each frame unchanged (design/recordings.md, "What a
// recording stores") and reads from it only the view it belongs to, its stamp,
// its flags, the entity paths of a scene message and where its largest section
// lies. The reader reads the same when it rebuilds an index by scanning.
// describe_frame() takes them from a frame that passes the protocol's frame
// checks 1 to 9 (net/wire.h, decode_frame), with the keys and sections of the
// 3.2 draft (design/wire-protocol-3-2.md). The message types and kinds that
// caliper/live_net.h does not define yet are the draft's proposals below; when
// the 3.2 codec lands, this file takes its decoders and nothing else changes.
#include <climits>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace caliper_rec {

// 3.2 draft proposals not yet in caliper/live_net.h (SCENE_UPDATE 0x0070,
// SCENE_CLEAR 0x0072 and the kind scene 6 are there).
constexpr uint16_t kMsgSceneTransforms = 0x0071;
constexpr uint16_t kMsgSceneClasses = 0x0073;
constexpr uint16_t kMsgText = 0x0074;
constexpr int64_t kKindText = 7;
constexpr int64_t kKindBars = 8;
constexpr unsigned kMaxTimelines = 8;              // CALIPER_NET_MAX_TIMELINES of the draft
constexpr int64_t kStampAbsent = INT64_MIN;         // CALIPER_NET_STAMP_ABSENT of the draft

// The flags an index entry keeps (design/recordings.md, "The timeline and keyframe index").
enum ItemFlag : uint16_t {
    kFlagStatic = 1,      // "static": present at every position
    kFlagState = 2,       // "state": part of the state burst of a new subscription
    kFlagReset = 4,       // SCENE_CLEAR "reset"
    kFlagRecursive = 8,   // SCENE_CLEAR "recursive"
    kFlagUnstamped = 16,  // no stamp in the frame: placed by the recorder on `time`
    kFlagReturns = 32,    // the first stamped update of an entity part, or the first since a
                          // clear or a reset removed it: never thinned, so that a keyframe's
                          // fallback to an older kept item never crosses a clear
};

// The parts a SCENE_CLEAR names, as bits; kPartAll when it names none.
enum PartBit : uint32_t {
    kPartTransform = 1u << 0,
    kPartCamera = 1u << 1,
    kPartPoints = 1u << 2,
    kPartLines = 1u << 3,
    kPartArrows = 1u << 4,
    kPartBoxes = 1u << 5,
    kPartMesh = 1u << 6,
    kPartImage = 1u << 7,
    kPartAll = 0xFFu,
};
uint32_t part_bit(const std::string& part);   // 0 for a name the draft does not list

enum class ItemKind : uint8_t {
    kViews,
    kControls,
    kSnapshot,
    kSeries,
    kText,
    kSceneUpdate,
    kSceneTransforms,
    kSceneClear,
    kSceneClasses,
};

struct TimelineDecl {
    std::string name;
    std::string kind;   // "sequence" or "time"
    bool epoch = false;
    bool operator==(const TimelineDecl& o) const { return name == o.name && kind == o.kind && epoch == o.epoch; }
};

struct ViewDecl {
    uint64_t id = 0;
    std::string name;
    int64_t kind = 0;
};

struct FrameInfo {
    uint16_t type = 0;
    uint16_t minor = 0;
    ItemKind item = ItemKind::kViews;
    std::string view;               // the view or scene; empty for VIEWS and CONTROLS
    int64_t kind = 0;               // the view's kind (CaliperNetKind and the draft's 6 to 8); 0 for the session
    uint16_t flags = 0;             // kFlagStatic, kFlagState, kFlagReset, kFlagRecursive from the frame
    std::vector<int64_t> stamp;     // the stamp, one value per timeline; for a section of a stamp per
                                    // value, the last value's; empty without a stamp section
    std::string path, part;         // SCENE_UPDATE's entity part; SCENE_CLEAR's path
    uint32_t clear_parts = 0;       // SCENE_CLEAR: the parts it clears (kPartAll without "parts")
    std::vector<std::string> paths; // SCENE_TRANSFORMS: the entities it moves
    uint64_t largest_offset = 0;    // where the largest section starts in the frame (0 without sections)
    uint64_t largest_size = 0;
    // VIEWS
    std::vector<ViewDecl> views;
    bool has_timelines = false;     // the key "timelines" is present
    std::vector<TimelineDecl> timelines;
};

// Describes a frame that a recording stores: VIEWS, CONTROLS, SNAPSHOT, SERIES,
// TEXT and the four scene messages. False with *err for a frame that fails the
// protocol's frame checks, a message type a recording does not store, or a key
// or section that breaks the draft (a stamp section that is not i64 of 1 to 8
// timelines, an entity path outside the grammar, an unknown part).
bool describe_frame(const uint8_t* frame, size_t n, FrameInfo* out, std::string* err);

// "heatmap", "image", "points", "series", "histogram", "scene", "text", "bars"; "" for another kind.
const char* kind_name(int64_t kind);
// The kind a channel holds: kind_name() of the view's kind, or "session".
std::string item_kind_name(const FrameInfo& info);

}  // namespace caliper_rec
