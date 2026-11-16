#include "recording/index_builder.h"

#include "caliper/live_net.h"

namespace caliper_rec {

// ---- SceneModel -----------------------------------------------------------------------

void SceneModel::add_entity(uint32_t id, uint16_t scene_channel, const std::string& path) {
    if (entities_.count(id)) return;
    entities_[id] = Ent{scene_channel, path};
    by_path_[{scene_channel, path}] = id;
}

void SceneModel::add_part_channel(uint16_t channel, uint32_t entity, uint32_t part_bit) {
    parts_[channel] = {entity, part_bit};
}

bool SceneModel::covers(uint32_t root, bool recursive, uint32_t entity) const {
    if (root == entity) return true;
    if (!recursive) return false;
    auto r = entities_.find(root);
    auto e = entities_.find(entity);
    if (r == entities_.end() || e == entities_.end() || r->second.scene != e->second.scene) return false;
    const std::string& rp = r->second.path;
    const std::string& ep = e->second.path;
    if (rp.empty()) return true;   // the root's subtree is the whole scene
    return ep.size() > rp.size() && ep.compare(0, rp.size(), rp) == 0 && ep[rp.size()] == '/';
}

bool SceneModel::part_of(uint16_t channel, uint32_t* entity, uint32_t* part_bit) const {
    auto it = parts_.find(channel);
    if (it == parts_.end()) return false;
    *entity = it->second.first;
    *part_bit = it->second.second;
    return true;
}

const std::string* SceneModel::path(uint32_t entity) const {
    auto it = entities_.find(entity);
    return it == entities_.end() ? nullptr : &it->second.path;
}

int64_t SceneModel::find(uint16_t scene_channel, const std::string& path) const {
    auto it = by_path_.find({scene_channel, path});
    return it == by_path_.end() ? -1 : (int64_t)it->second;
}

// ---- SceneLayer ---------------------------------------------------------------------------

void SceneLayer::clear(const SceneModel& model, uint32_t entity, bool recursive, uint32_t mask) {
    for (auto it = parts.begin(); it != parts.end();) {
        uint32_t ent = 0, bit = 0;
        if (model.part_of(it->first, &ent, &bit) && (bit & mask) && model.covers(entity, recursive, ent))
            it = parts.erase(it);
        else
            ++it;
    }
    if (mask & kPartTransform) {
        for (auto it = transforms.begin(); it != transforms.end();) {
            if (model.covers(entity, recursive, it->first))
                it = transforms.erase(it);
            else
                ++it;
        }
    }
}

// ---- IndexBuilder -------------------------------------------------------------------------

uint32_t IndexBuilder::entity(uint16_t scene_channel, const std::string& path, bool* added) {
    auto key = std::make_pair(scene_channel, path);
    auto it = entity_ids_.find(key);
    if (it != entity_ids_.end()) {
        if (added) *added = false;
        return it->second;
    }
    const uint32_t id = (uint32_t)entities_.size();
    entity_ids_.emplace(key, id);
    entities_.push_back(EntityDef{id, scene_channel, path});
    model_.add_entity(id, scene_channel, path);
    if (added) *added = true;
    return id;
}

void IndexBuilder::add_channel(const ChannelDef& def, std::vector<EntityDef>* added) {
    if (def.role != "scene_part") return;
    bool is_new = false;
    const uint32_t ent = entity(def.scene_channel, def.path, &is_new);
    if (is_new && added) added->push_back(entities_[ent]);
    model_.add_part_channel(def.id, ent, part_bit(def.part));
}

void IndexBuilder::apply(Track& tr, const Entry& e, const ChannelDef& channel, const std::vector<uint32_t>& moved) {
    if (e.flags & kFlagReset) {
        tr.stamped.reset();
        return;
    }
    if (e.flags & kFlagStatic) return;   // the static layer is not part of a keyframe
    switch (e.type) {
        case CALIPER_NET_MSG_SCENE_UPDATE: tr.stamped.update(channel.id, e.ordinal); break;
        case kMsgSceneTransforms:
            for (uint32_t ent : moved) tr.stamped.move(ent, e.ordinal);
            break;
        case kMsgSceneClasses: tr.stamped.set_classes(e.ordinal); break;
        case CALIPER_NET_MSG_SCENE_CLEAR:
            if (e.entity >= 0)
                tr.stamped.clear(model_, (uint32_t)e.entity, (e.flags & kFlagRecursive) != 0, e.clear_mask);
            break;
        default: break;
    }
}

void IndexBuilder::maybe_keyframe(Track& tr, uint16_t scene, const Entry& e, size_t timelines, int64_t log_time,
                                  Added* out) {
    if (!(e.flags & kFlagStatic))
        for (size_t t = 0; t < timelines && t < kMaxTimelines; ++t)
            if (e.stamp[t] != kStampAbsent && (tr.newest[t] == kStampAbsent || e.stamp[t] > tr.newest[t]))
                tr.newest[t] = e.stamp[t];
    if (!tr.started) {
        tr.started = true;
        tr.last_time = log_time;
    }
    ++tr.items_since;
    if (tr.items_since < policy_.items && log_time - tr.last_time < policy_.interval_ns) return;
    tr.items_since = 0;
    tr.last_time = log_time;
    Keyframe k;
    k.scene_channel = scene;
    k.after_item = e.item;
    for (size_t t = 0; t < timelines && t < kMaxTimelines; ++t) k.stamp[t] = tr.newest[t];
    for (const auto& p : tr.stamped.parts) k.keys.push_back(KeyframeKey{KeyKind::kPart, p.first, (uint32_t)p.second});
    for (const auto& p : tr.stamped.transforms)
        k.keys.push_back(KeyframeKey{KeyKind::kTransforms, p.first, (uint32_t)p.second});
    if (tr.stamped.has_classes) k.keys.push_back(KeyframeKey{KeyKind::kClasses, scene, (uint32_t)tr.stamped.classes});
    if (out) {
        out->has_keyframe = true;
        out->keyframe = std::move(k);
    }
}

void IndexBuilder::add(Entry& e, const ChannelDef& channel, const FrameInfo& info, size_t timelines,
                       int64_t log_time, Added* out) {
    if (out) *out = Added();
    if (channel.kind != "scene") return;
    const uint16_t scene = channel.role == "scene_part" ? channel.scene_channel : channel.id;
    std::vector<uint32_t> moved;
    bool added = false;
    switch (info.item) {
        case ItemKind::kSceneUpdate: {
            const uint32_t ent = entity(scene, channel.path, &added);
            if (added && out) out->entities.push_back(entities_[ent]);
            e.entity = (int32_t)ent;
            break;
        }
        case ItemKind::kSceneClear: {
            const uint32_t ent = entity(scene, info.path, &added);
            if (added && out) out->entities.push_back(entities_[ent]);
            e.entity = (int32_t)ent;
            e.clear_mask = info.clear_parts;
            break;
        }
        case ItemKind::kSceneTransforms:
            for (const auto& p : info.paths) {
                const uint32_t ent = entity(scene, p, &added);
                if (added && out) out->entities.push_back(entities_[ent]);
                moved.push_back(ent);
                if (out) out->transforms.push_back(TransformRef{e.item, ent});
            }
            break;
        default: break;
    }
    Track& tr = tracks_[scene];
    if (e.type == CALIPER_NET_MSG_SCENE_UPDATE && !(e.flags & kFlagStatic) && !tr.stamped.parts.count(channel.id))
        e.flags |= kFlagReturns;
    apply(tr, e, channel, moved);
    maybe_keyframe(tr, scene, e, timelines, log_time, out);
}

void IndexBuilder::track(const Entry& e, const ChannelDef& channel, const std::vector<uint32_t>& moved,
                         size_t timelines, int64_t log_time, Added* out) {
    if (out) *out = Added();
    if (channel.kind != "scene") return;
    const uint16_t scene = channel.role == "scene_part" ? channel.scene_channel : channel.id;
    Track& tr = tracks_[scene];
    apply(tr, e, channel, moved);
    maybe_keyframe(tr, scene, e, timelines, log_time, out);
}

}  // namespace caliper_rec
