#pragma once
// index_builder.h: how a scene's items make its state, and the builder that
// turns the items of a recording into index entries, entities, entity
// transforms and keyframes (design/recordings.md, "Keyframes for scenes").
//
// A scene's state has two layers. The stamped layer is what latest-at finds at
// a cursor: for each entity part its newest update, for each entity its newest
// entity transform, and the class table, with the stamped clears applied. The
// static layer holds the static items, which are present at every position and
// are replaced only by newer static items, removed only by a static clear or a
// reset. At a cursor the stamped item of a part wins over its static one. A
// reset empties both layers. Keyframes list the stamped layer only; a reader
// finds the static layer from the static items themselves.
//
// The writer and the reader apply items through the same SceneLayer, so a
// keyframe written by the recorder and a state replayed by the reader follow
// one rule. A SceneLayer refers to items by a number of the caller's choice:
// the writer's keyframes use the ordinal on the item's channel, the reader the
// item's arrival number.
#include "recording/frame_info.h"
#include "recording/index.h"

#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace caliper_rec {

// The entities of a recording and the entity parts that the scene part
// channels carry.
class SceneModel {
public:
    // Registers an entity (idempotent).
    void add_entity(uint32_t id, uint16_t scene_channel, const std::string& path);
    void add_part_channel(uint16_t channel, uint32_t entity, uint32_t part_bit);
    // Whether a clear of `root` (and its subtree when recursive) reaches `entity`.
    bool covers(uint32_t root, bool recursive, uint32_t entity) const;
    bool part_of(uint16_t channel, uint32_t* entity, uint32_t* part_bit) const;
    const std::string* path(uint32_t entity) const;
    // The entity's id, or -1.
    int64_t find(uint16_t scene_channel, const std::string& path) const;

private:
    struct Ent {
        uint16_t scene = 0;
        std::string path;
    };
    std::unordered_map<uint32_t, Ent> entities_;
    std::map<std::pair<uint16_t, std::string>, uint32_t> by_path_;
    std::unordered_map<uint16_t, std::pair<uint32_t, uint32_t>> parts_;
};

struct SceneLayer {
    std::map<uint16_t, uint64_t> parts;        // part channel -> item
    std::map<uint32_t, uint64_t> transforms;   // entity -> the SCENE_TRANSFORMS item
    bool has_classes = false;
    uint64_t classes = 0;

    void reset() { *this = SceneLayer(); }
    void update(uint16_t part_channel, uint64_t ref) { parts[part_channel] = ref; }
    void move(uint32_t entity, uint64_t ref) { transforms[entity] = ref; }
    void set_classes(uint64_t ref) {
        has_classes = true;
        classes = ref;
    }
    // A clear of `entity` (its subtree when recursive) of the parts in `mask`.
    void clear(const SceneModel& model, uint32_t entity, bool recursive, uint32_t mask);
};

struct KeyframePolicy {
    int64_t interval_ns = 2000000000;   // a keyframe every 2 seconds of `time`
    uint32_t items = 512;               // or every 512 items of the scene
};

class IndexBuilder {
public:
    explicit IndexBuilder(KeyframePolicy policy = KeyframePolicy()) : policy_(policy) {}

    // The recording-wide id of an entity, made when it is new (*added).
    uint32_t entity(uint16_t scene_channel, const std::string& path, bool* added);
    const std::vector<EntityDef>& entities() const { return entities_; }
    const SceneModel& model() const { return model_; }
    // Registers a channel; a scene part channel gets its entity.
    void add_channel(const ChannelDef& def, std::vector<EntityDef>* added);

    struct Added {
        std::vector<EntityDef> entities;
        std::vector<TransformRef> transforms;
        bool has_keyframe = false;
        Keyframe keyframe;
    };
    // Completes e.entity and e.clear_mask from the frame, tracks the scene's
    // stamped state and makes a keyframe when one is due. `channel` is the
    // entry's channel; `timelines` the number of timelines in use; `log_time`
    // the item's time.
    void add(Entry& e, const ChannelDef& channel, const FrameInfo& info, size_t timelines, int64_t log_time,
             Added* out);
    // As add(), from an entry whose entity and clear mask are known and the
    // entities the item moves (SCENE_TRANSFORMS): for a rebuild from the index
    // of another segment and for compaction.
    void track(const Entry& e, const ChannelDef& channel, const std::vector<uint32_t>& moved, size_t timelines,
               int64_t log_time, Added* out);

private:
    struct Track {
        SceneLayer stamped;
        uint32_t items_since = 0;
        bool started = false;
        int64_t last_time = 0;
        int64_t newest[kMaxTimelines];
        Track() {
            for (auto& s : newest) s = kStampAbsent;
        }
    };
    void apply(Track& tr, const Entry& e, const ChannelDef& channel, const std::vector<uint32_t>& moved);
    void maybe_keyframe(Track& tr, uint16_t scene, const Entry& e, size_t timelines, int64_t log_time, Added* out);

    KeyframePolicy policy_;
    SceneModel model_;
    std::vector<EntityDef> entities_;
    std::map<std::pair<uint16_t, std::string>, uint32_t> entity_ids_;
    std::unordered_map<uint16_t, Track> tracks_;
};

}  // namespace caliper_rec
