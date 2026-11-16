#pragma once
// recording_reader.h: a recording read back as a whole (design/recordings.md,
// "Opening a recording", "What each view shows at the cursor"): a single
// .mcap file, or a folder of segments through its manifest, or one segment
// alone, which reads as its part of the recording.
//
// Opening takes the writer's lock for a moment to learn whether a writer is
// alive. With a writer, the recording is read as it is being written, up to its
// last commit (state kRecording), and refresh() follows it. Without one, a
// roll-over that a crash interrupted is completed, each segment without a
// footer is repaired (recovery.h), the manifest says so (state kRecovered), and
// the lock is released; with recovery turned off the segments are read up to
// their last commit and nothing changes (kTorn).
//
// Queries follow latest-at: for a view, the newest item stamped at or before
// the cursor, among equal stamps the one recorded last, with the newest static
// item as the fallback. A scene's state is its static layer (its static items
// in arrival order, emptied by a reset) under its stamped layer at the cursor.
// On a timeline whose stamps never decrease in arrival order and are never
// absent among the scene's stamped items, the stamped layer comes from the
// newest keyframe at or before the cursor and the entries after it up to the
// cursor; on any other timeline from a replay of the scene's stamped items at
// or before the cursor in the order of their stamps and arrival, in which a
// static reset removes what arrived before it. Thinning never invalidates a
// keyframe: a key names a channel and an ordinal, and the reader takes the
// newest kept item at or before that ordinal. The class is not thread-safe.
#include "recording/frame_info.h"
#include "recording/index.h"
#include "recording/index_builder.h"
#include "recording/manifest.h"
#include "recording/segment_reader.h"

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace caliper_rec {

struct OpenOptions {
    SegmentReader::Options segment;
    bool recover = true;   // repair segments whose writer is gone
};

struct ItemRef {
    uint32_t segment = 0;   // which segment holds it
    Entry entry;            // its entity in the reader's numbering
};

struct SceneState {
    std::map<uint16_t, size_t> parts;        // entity part channel -> item (index into items())
    std::map<uint32_t, size_t> transforms;   // entity -> its SCENE_TRANSFORMS item
    std::optional<size_t> classes;           // the class table's item
    bool used_keyframe = false;              // the stamped layer started from a keyframe
    bool operator==(const SceneState& o) const {
        return parts == o.parts && transforms == o.transforms && classes == o.classes;
    }
};

class Recording {
public:
    enum class State { kComplete, kRecording, kRecovered, kTorn };

    static std::unique_ptr<Recording> open(const std::string& path, const OpenOptions& options, std::string* err,
                                           ReadError* code = nullptr);
    // Follows a recording being written: new commits, new segments, the close.
    bool refresh(std::string* err);

    State state() const { return state_; }
    bool is_folder() const { return folder_; }
    const std::string& uid() const { return uid_; }
    const std::vector<TimelineDecl>& timelines() const { return timelines_; }
    int timeline(const std::string& name) const;   // its id, or -1
    const std::vector<ChannelDef>& channels() const { return channels_; }
    const ChannelDef* channel(uint16_t id) const;
    // The channel of a view or a scene by its name; nullptr when there is none.
    const ChannelDef* view(const std::string& name) const;
    size_t size() const { return items_.size(); }
    const ItemRef& item(size_t i) const { return items_[i]; }
    // The index of an item by its number, or -1 (thinned, or not recorded).
    int64_t find_item(uint64_t item) const;
    bool frame(size_t i, FrameRef* out, std::string* err) const;
    const std::string* entity_path(uint32_t entity) const { return model_.path(entity); }
    size_t segment_count() const { return segments_.size(); }
    const SegmentReader& segment(size_t i) const { return *segments_[i]; }
    const std::vector<std::string>& warnings() const { return warnings_; }

    // The latest-at item of a view's channel at `value` on timeline `t`.
    std::optional<size_t> latest_at(uint16_t channel, int t, int64_t value) const;
    // The state of a scene (its scene_control channel) at `value` on timeline `t`.
    SceneState scene_state(uint16_t scene, int t, int64_t value) const;
    // The same by a replay of every stamped item, without keyframes.
    SceneState scene_state_by_replay(uint16_t scene, int t, int64_t value) const;
    // Whether the scene's stamped items never decrease and are never absent on t.
    bool monotonic(uint16_t scene, int t) const;
    // The items of a channel (or of a scene and its parts) stamped in (lo, hi]
    // on t, in the order of their stamps and arrival: what a forward replay
    // from lo to hi passes.
    std::vector<size_t> between(uint16_t channel, int t, int64_t lo, int64_t hi) const;

private:
    Recording() = default;
    bool open_file(const std::string& path, std::string* err, ReadError* code);
    bool open_folder(const std::string& dir, std::string* err, ReadError* code);
    bool add_segment(std::unique_ptr<SegmentReader> seg, std::string* err, ReadError* code);
    // Takes in what a segment's index holds beyond what was taken before.
    bool absorb(size_t seg_no, std::string* err);
    void build_caches() const;
    void reset_caches() const;
    // The newest kept item of a channel at or before an ordinal.
    std::optional<size_t> at_ordinal(uint16_t channel, uint32_t ordinal) const;
    void apply(SceneLayer& layer, size_t i) const;

    OpenOptions opt_;
    std::string path_;
    bool folder_ = false;
    State state_ = State::kComplete;
    std::string uid_;
    std::vector<std::unique_ptr<SegmentReader>> segments_;
    struct Absorbed {
        size_t entries = 0, entities = 0, transforms = 0, keyframes = 0;
    };
    std::vector<Absorbed> absorbed_;             // how much of each segment's index was taken in
    std::vector<std::map<uint32_t, uint32_t>> entity_maps_;   // per segment: its entity id -> the reader's
    std::vector<TimelineDecl> timelines_;
    std::vector<ChannelDef> channels_;
    std::map<uint16_t, size_t> channel_pos_;
    std::vector<ItemRef> items_;
    std::map<uint64_t, std::vector<uint32_t>> moved_;   // SCENE_TRANSFORMS item number -> entities
    std::vector<std::pair<uint32_t, Keyframe>> keyframes_;   // (segment, keyframe in the reader's entities)
    SceneModel model_;
    std::map<std::pair<uint16_t, std::string>, uint32_t> entity_ids_;
    std::vector<std::string> warnings_;
    Manifest manifest_;

    // Caches, built when first asked.
    mutable std::map<uint16_t, std::vector<size_t>> by_channel_;           // channel -> items in arrival order
    mutable std::map<uint16_t, std::vector<size_t>> by_scene_;             // scene -> its items and its parts'
    mutable std::map<std::pair<uint16_t, int>, std::vector<std::pair<int64_t, size_t>>> sorted_;
    mutable std::map<std::pair<uint16_t, int>, bool> monotonic_;
    mutable bool cached_ = false;
};

}  // namespace caliper_rec
