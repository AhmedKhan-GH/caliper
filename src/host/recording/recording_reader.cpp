#include "recording/recording_reader.h"

#include "caliper/live_net.h"
#include "recording/recovery.h"

#include <algorithm>

namespace caliper_rec {

namespace {

bool fail(std::string* err, ReadError* code, ReadError c, const std::string& why) {
    if (err) *err = why;
    if (code) *code = c;
    return false;
}

bool ends_with(const std::string& s, const std::string& tail) {
    return s.size() >= tail.size() && s.compare(s.size() - tail.size(), tail.size(), tail) == 0;
}

}  // namespace

std::unique_ptr<Recording> Recording::open(const std::string& path_in, const OpenOptions& options, std::string* err,
                                           ReadError* code) {
    if (code) *code = ReadError::kNone;
    std::unique_ptr<Recording> r(new Recording());
    r->opt_ = options;
    std::string path = path_in;
    while (path.size() > 1 && path.back() == '/') path.pop_back();
    if (base_name(path) == kManifestName) path = parent_dir(path);
    r->path_ = path;
    std::string why;
    // A roll-over that a crash interrupted: complete it, when no writer is at it.
    const std::string tmp = path + ".tmp";
    if (options.recover && is_directory(tmp)) {
        File lock;
        bool busy = false;
        if (File::open_lock_file(join_path(tmp, kLockName), &lock, &why) && lock.try_lock(&busy, &why)) {
            bool ok = true;
            if (path_exists(join_path(tmp, kManifestName))) {
                if (path_exists(path) && !is_directory(path))
                    ok = rename_path(path, join_path(tmp, segment_file_name(0)), &why);
                ok = ok && !path_exists(path) && rename_path(tmp, path, &why) && sync_dir(parent_dir(path), nullptr, &why);
                if (ok) r->warnings_.push_back("an interrupted roll-over was completed");
            } else {
                lock.close();
                ok = remove_flat_dir(tmp, &why);
                if (ok) r->warnings_.push_back("an interrupted roll-over was undone");
            }
            if (!ok) {
                fail(err, code, ReadError::kIo, "caliper: cannot complete the roll-over of " + path + ": " + why);
                return nullptr;
            }
        }
    }
    const bool ok = is_directory(path) ? r->open_folder(path, err, code) : r->open_file(path, err, code);
    if (!ok) return nullptr;
    return r;
}

bool Recording::open_file(const std::string& path, std::string* err, ReadError* code) {
    std::string why;
    if (!path_exists(path)) return fail(err, code, ReadError::kIo, "caliper: not a recording: " + path);
    bool busy = false;
    {
        File f;
        if (!File::open_ro(path, &f, &why)) return fail(err, code, ReadError::kIo, "caliper: cannot read " + path);
        if (!f.try_lock(&busy, &why) && !busy) busy = false;
    }   // the lock, if taken, goes with the descriptor
    ReadError rc = ReadError::kNone;
    auto seg = SegmentReader::open(path, opt_.segment, err, &rc);
    if (!seg) {
        if (code) *code = rc;
        return false;
    }
    if (busy) {
        state_ = State::kRecording;
    } else if (!seg->complete()) {
        if (opt_.recover) {
            RecoveryResult rr;
            if (!recover_segment(path, true, false, nullptr, &rr, err, code)) return false;
            seg = SegmentReader::open(path, opt_.segment, err, &rc);
            if (!seg) {
                if (code) *code = rc;
                return false;
            }
            state_ = State::kRecovered;
            warnings_.push_back("the recording was recovered after its writer stopped: cut at byte " +
                                std::to_string(rr.cut_at) + " of " + std::to_string(rr.bytes_before) + ", " +
                                std::to_string(rr.items) + " items kept");
        } else {
            state_ = State::kTorn;
            warnings_.push_back("the recording has no footer and is read up to its last commit");
        }
    }
    const std::string segment = meta_value(seg->segment_meta(), "segment");
    if (!segment.empty() && segment != "0")
        warnings_.push_back("segment " + segment + " of recording " + meta_value(seg->segment_meta(), "uid") +
                            ", read alone");
    return add_segment(std::move(seg), err, code);
}

bool Recording::open_folder(const std::string& dir, std::string* err, ReadError* code) {
    folder_ = true;
    std::string why;
    File lock;
    bool busy = false, locked = false;
    if (File::open_lock_file(join_path(dir, kLockName), &lock, &why)) locked = lock.try_lock(&busy, &why);
    if (!Manifest::read(join_path(dir, kManifestName), &manifest_, &why))
        return fail(err, code, ReadError::kDamaged, "caliper: not a recording: " + dir + ": " + why);
    uid_ = manifest_.uid;
    // The manifest's segments, then any segment file it does not list, by name.
    std::vector<std::string> names;
    for (const auto& s : manifest_.segments) names.push_back(s.file);
    std::vector<std::string> all;
    if (!list_dir(dir, &all, &why)) return fail(err, code, ReadError::kIo, "caliper: " + why);
    for (const auto& n : all)
        if (segment_number(n) >= 0 && std::find(names.begin(), names.end(), n) == names.end()) {
            names.push_back(n);
            warnings_.push_back("segment " + n + " is not in the manifest");
        }
    if (busy) state_ = State::kRecording;
    bool changed = false;
    for (const auto& n : names) {
        const std::string p = join_path(dir, n);
        if (!path_exists(p)) continue;   // a segment the manifest lists before it was created
        ReadError rc = ReadError::kNone;
        auto seg = SegmentReader::open(p, opt_.segment, err, &rc);
        if (!seg) {
            if (code) *code = rc;
            return false;
        }
        if (!seg->complete() && !busy) {
            if (opt_.recover && locked) {
                RecoveryResult rr;
                if (!recover_segment(p, false, false, nullptr, &rr, err, code)) return false;
                seg = SegmentReader::open(p, opt_.segment, err, &rc);
                if (!seg) {
                    if (code) *code = rc;
                    return false;
                }
                state_ = State::kRecovered;
                warnings_.push_back("segment " + n + " was recovered: " + std::to_string(rr.items) + " items kept");
                bool listed = false;
                for (auto& s : manifest_.segments)
                    if (s.file == n) {
                        s.state = "closed";
                        s.recovered = true;
                        s.bytes = rr.bytes_after;
                        s.items = rr.items;
                        listed = true;
                    }
                if (!listed) {
                    manifest_.segments.push_back(ManifestSegment{n, "closed", rr.bytes_after, seg->index().first_entry,
                                                                 rr.items, true, 0});
                }
                changed = true;
            } else {
                state_ = State::kTorn;
                warnings_.push_back("segment " + n + " has no footer and is read up to its last commit");
            }
        }
        if (!add_segment(std::move(seg), err, code)) return false;
    }
    if (changed) {
        ++manifest_.generation;
        if (!replace_file(join_path(dir, kManifestName), manifest_.to_json(), nullptr, &why))
            return fail(err, code, ReadError::kIo, "caliper: " + why);
    }
    return true;
}

bool Recording::add_segment(std::unique_ptr<SegmentReader> seg, std::string* err, ReadError* code) {
    const std::string uid = meta_value(seg->segment_meta(), "uid");
    if (uid_.empty()) uid_ = uid;
    if (!uid.empty() && uid != uid_)
        return fail(err, code, ReadError::kDamaged, "caliper: segment " + seg->path() + " belongs to another recording");
    segments_.push_back(std::move(seg));
    entity_maps_.emplace_back();
    absorbed_.push_back(Absorbed());
    return absorb(segments_.size() - 1, err);
}

bool Recording::absorb(size_t seg_no, std::string* err) {
    const SegmentReader& seg = *segments_[seg_no];
    const SegmentIndex& idx = seg.index();
    Absorbed& done = absorbed_[seg_no];
    // Channels.
    for (const auto& c : seg.channels()) {
        auto it = channel_pos_.find(c.id);
        if (it != channel_pos_.end()) {
            if (!(channels_[it->second] == c)) {
                if (err) *err = "caliper: two segments define channel " + std::to_string(c.id) + " differently";
                return false;
            }
            continue;
        }
        channel_pos_[c.id] = channels_.size();
        channels_.push_back(c);
    }
    // Timelines: a later segment may know more of them, never others.
    for (size_t t = 0; t < std::min(idx.timelines.size(), timelines_.size()); ++t)
        if (!(idx.timelines[t] == timelines_[t])) {
            if (err) *err = "caliper: two segments declare timeline " + std::to_string(t) + " differently";
            return false;
        }
    if (idx.timelines.size() > timelines_.size()) timelines_ = idx.timelines;
    // Entities, in the reader's numbering.
    auto& emap = entity_maps_[seg_no];
    for (size_t i = done.entities; i < idx.entities.size(); ++i) {
        const EntityDef& e = idx.entities[i];
        auto key = std::make_pair(e.scene_channel, e.path);
        auto it = entity_ids_.find(key);
        uint32_t id;
        if (it == entity_ids_.end()) {
            id = (uint32_t)entity_ids_.size();
            entity_ids_.emplace(key, id);
            model_.add_entity(id, e.scene_channel, e.path);
        } else {
            id = it->second;
        }
        emap[e.id] = id;
    }
    done.entities = idx.entities.size();
    for (const auto& c : channels_)
        if (c.role == "scene_part") {
            auto it = entity_ids_.find(std::make_pair(c.scene_channel, c.path));
            uint32_t id;
            if (it == entity_ids_.end()) {
                id = (uint32_t)entity_ids_.size();
                entity_ids_.emplace(std::make_pair(c.scene_channel, c.path), id);
                model_.add_entity(id, c.scene_channel, c.path);
            } else {
                id = it->second;
            }
            model_.add_part_channel(c.id, id, part_bit(c.part));
        }
    auto translate = [&](uint32_t id, uint32_t* out) {
        auto it = emap.find(id);
        if (it == emap.end()) return false;
        *out = it->second;
        return true;
    };
    // Entries.
    for (size_t i = done.entries; i < idx.entries.size(); ++i) {
        ItemRef r;
        r.segment = (uint32_t)seg_no;
        r.entry = idx.entries[i];
        if (r.entry.entity >= 0) {
            uint32_t id = 0;
            if (!translate((uint32_t)r.entry.entity, &id)) {
                if (err) *err = "caliper: item " + std::to_string(r.entry.item) + " names an undefined entity";
                return false;
            }
            r.entry.entity = (int32_t)id;
        }
        if (!items_.empty() && r.entry.item <= items_.back().entry.item) {
            if (err) *err = "caliper: items out of arrival order at item " + std::to_string(r.entry.item);
            return false;
        }
        items_.push_back(r);
    }
    done.entries = idx.entries.size();
    for (size_t i = done.transforms; i < idx.transforms.size(); ++i) {
        uint32_t id = 0;
        if (translate(idx.transforms[i].entity, &id)) moved_[idx.transforms[i].item].push_back(id);
    }
    done.transforms = idx.transforms.size();
    for (size_t i = done.keyframes; i < idx.keyframes.size(); ++i) {
        Keyframe k = idx.keyframes[i];
        bool ok = true;
        for (auto& key : k.keys)
            if (key.kind == KeyKind::kTransforms) ok = ok && translate(key.id, &key.id);
        if (ok) keyframes_.emplace_back((uint32_t)seg_no, std::move(k));
    }
    done.keyframes = idx.keyframes.size();
    if (seg.rebuilt()) {
        const std::string w = "segment " + base_name(seg.path()) + " had no usable index and was read by its chunks";
        if (std::find(warnings_.begin(), warnings_.end(), w) == warnings_.end()) warnings_.push_back(w);
    }
    reset_caches();
    return true;
}

bool Recording::refresh(std::string* err) {
    if (state_ != State::kRecording) return true;
    std::string why;
    if (!folder_ && is_directory(path_)) {
        // The file rolled over into a folder: read the folder from the start.
        ReadError code = ReadError::kNone;
        OpenOptions o = opt_;
        auto fresh = Recording::open(path_, o, err, &code);
        if (!fresh) return false;
        *this = std::move(*fresh);
        return true;
    }
    if (folder_) {
        Manifest m;
        if (Manifest::read(join_path(path_, kManifestName), &m, &why)) manifest_ = m;
        for (size_t k = 0; k < manifest_.segments.size(); ++k) {
            if (k < segments_.size()) continue;
            const std::string p = join_path(path_, manifest_.segments[k].file);
            if (!path_exists(p)) break;
            auto seg = SegmentReader::open(p, opt_.segment, &why);
            if (!seg) break;   // created but not yet past its preamble: next time
            if (!add_segment(std::move(seg), err, nullptr)) return false;
        }
    }
    for (size_t k = 0; k < segments_.size(); ++k) {
        if (segments_[k]->complete()) continue;
        if (!segments_[k]->refresh(err)) return false;
        if (!absorb(k, err)) return false;
    }
    // The writer is gone when its lock is free and every segment is finished.
    bool all = true;
    for (const auto& s : segments_) all = all && s->complete();
    if (all) {
        File f;
        bool busy = false;
        const std::string lock_path = folder_ ? join_path(path_, kLockName) : path_;
        if (File::open_ro(lock_path, &f, &why)) {
            f.try_lock(&busy, &why);
            if (!busy) state_ = State::kComplete;
        }
    }
    return true;
}

int Recording::timeline(const std::string& name) const {
    for (size_t t = 0; t < timelines_.size(); ++t)
        if (timelines_[t].name == name) return (int)t;
    return -1;
}

const ChannelDef* Recording::channel(uint16_t id) const {
    auto it = channel_pos_.find(id);
    return it == channel_pos_.end() ? nullptr : &channels_[it->second];
}

const ChannelDef* Recording::view(const std::string& name) const {
    for (const auto& c : channels_)
        if ((c.role == "view" || c.role == "scene_control") && c.view == name) return &c;
    return nullptr;
}

int64_t Recording::find_item(uint64_t item) const {
    auto it = std::lower_bound(items_.begin(), items_.end(), item,
                               [](const ItemRef& r, uint64_t v) { return r.entry.item < v; });
    if (it == items_.end() || it->entry.item != item) return -1;
    return it - items_.begin();
}

bool Recording::frame(size_t i, FrameRef* out, std::string* err) const {
    if (i >= items_.size()) {
        if (err) *err = "no item " + std::to_string(i);
        return false;
    }
    const ItemRef& r = items_[i];
    // The segment's own entry: the frame does not depend on the entity's numbering.
    Entry e = r.entry;
    return segments_[r.segment]->frame(e, out, err);
}

void Recording::reset_caches() const {
    by_channel_.clear();
    by_scene_.clear();
    sorted_.clear();
    monotonic_.clear();
    ranges_.clear();
    all_sorted_.clear();
    cached_ = false;
}

std::optional<size_t> Recording::at_ordinal(uint16_t ch, uint32_t ordinal) const {
    auto it = by_channel_.find(ch);
    if (it == by_channel_.end() || it->second.empty()) return std::nullopt;
    const auto& v = it->second;
    // Ordinals grow with arrival on a channel: the last item at or before the ordinal.
    auto pos = std::upper_bound(v.begin(), v.end(), ordinal,
                                [&](uint32_t o, size_t i) { return o < items_[i].entry.ordinal; });
    if (pos == v.begin()) return std::nullopt;
    return *(pos - 1);
}

void Recording::apply(SceneLayer& layer, size_t i) const {
    const Entry& e = items_[i].entry;
    if (e.flags & kFlagReset) {
        layer.reset();
        return;
    }
    switch (e.type) {
        case CALIPER_NET_MSG_SCENE_UPDATE: layer.update(e.channel, i); break;
        case kMsgSceneTransforms: {
            auto it = moved_.find(e.item);
            if (it != moved_.end())
                for (uint32_t ent : it->second) layer.move(ent, i);
            break;
        }
        case kMsgSceneClasses: layer.set_classes(i); break;
        case CALIPER_NET_MSG_SCENE_CLEAR:
            if (e.entity >= 0) layer.clear(model_, (uint32_t)e.entity, (e.flags & kFlagRecursive) != 0, e.clear_mask);
            break;
        default: break;
    }
}

void Recording::build_caches() const {
    if (cached_) return;
    std::map<uint16_t, uint16_t> scene_for;
    for (const auto& c : channels_) {
        if (c.role == "scene_control") scene_for[c.id] = c.id;
        if (c.role == "scene_part") scene_for[c.id] = c.scene_channel;
    }
    for (size_t i = 0; i < items_.size(); ++i) {
        const uint16_t ch = items_[i].entry.channel;
        by_channel_[ch].push_back(i);
        auto s = scene_for.find(ch);
        if (s != scene_for.end()) by_scene_[s->second].push_back(i);
    }
    cached_ = true;
}

std::optional<size_t> Recording::latest_at(uint16_t ch, int t, int64_t value) const {
    build_caches();
    if (t < 0 || t >= (int)kMaxTimelines) return std::nullopt;
    auto key = std::make_pair(ch, t);
    auto it = sorted_.find(key);
    if (it == sorted_.end()) {
        std::vector<std::pair<int64_t, size_t>> v;
        for (size_t i : by_channel_[ch]) {
            const Entry& e = items_[i].entry;
            if (!(e.flags & kFlagStatic) && e.stamp[t] != kStampAbsent) v.emplace_back(e.stamp[t], i);
        }
        std::sort(v.begin(), v.end());
        it = sorted_.emplace(key, std::move(v)).first;
    }
    const auto& v = it->second;
    auto pos = std::upper_bound(v.begin(), v.end(), std::make_pair(value, SIZE_MAX));
    if (pos != v.begin()) return (pos - 1)->second;
    // The newest static item.
    const auto& all = by_channel_[ch];
    for (auto r = all.rbegin(); r != all.rend(); ++r)
        if (items_[*r].entry.flags & kFlagStatic) return *r;
    return std::nullopt;
}

bool Recording::monotonic(uint16_t scene, int t) const {
    build_caches();
    if (t < 0 || t >= (int)kMaxTimelines) return false;
    auto key = std::make_pair(scene, t);
    auto it = monotonic_.find(key);
    if (it != monotonic_.end()) return it->second;
    bool ok = true;
    int64_t last = INT64_MIN;
    for (size_t i : by_scene_[scene]) {
        const Entry& e = items_[i].entry;
        if (e.flags & kFlagStatic) continue;
        if (e.stamp[t] == kStampAbsent || e.stamp[t] < last) {
            ok = false;
            break;
        }
        last = e.stamp[t];
    }
    monotonic_[key] = ok;
    return ok;
}

namespace {

SceneState combine(const SceneLayer& st, const SceneLayer& stamped) {
    SceneState r;
    for (const auto& p : st.parts) r.parts[p.first] = (size_t)p.second;
    for (const auto& p : stamped.parts) r.parts[p.first] = (size_t)p.second;
    for (const auto& p : st.transforms) r.transforms[p.first] = (size_t)p.second;
    for (const auto& p : stamped.transforms) r.transforms[p.first] = (size_t)p.second;
    if (stamped.has_classes)
        r.classes = (size_t)stamped.classes;
    else if (st.has_classes)
        r.classes = (size_t)st.classes;
    return r;
}

}  // namespace

SceneState Recording::scene_state(uint16_t scene, int t, int64_t value) const {
    if (!monotonic(scene, t)) return scene_state_by_replay(scene, t, value);
    const auto& items = by_scene_[scene];
    SceneLayer statics, stamped;
    for (size_t i : items) {
        const Entry& e = items_[i].entry;
        if (e.flags & kFlagReset) statics.reset();
        if (e.flags & kFlagStatic) apply(statics, i);
    }
    // The newest keyframe of the scene at or before the cursor.
    const Keyframe* kf = nullptr;
    for (const auto& k : keyframes_) {
        if (k.second.scene_channel != scene || k.second.stamp[t] == kStampAbsent) continue;
        if (k.second.stamp[t] > value) break;
        kf = &k.second;
    }
    uint64_t after = 0;
    bool from_kf = false;
    if (kf) {
        bool resolved = true;
        for (const auto& key : kf->keys) {
            const uint16_t ch = key.kind == KeyKind::kPart ? (uint16_t)key.id : scene;
            const std::optional<size_t> i = at_ordinal(ch, key.ordinal);
            if (!i) {
                resolved = false;
                break;
            }
            if (key.kind == KeyKind::kPart) stamped.update(ch, *i);
            if (key.kind == KeyKind::kTransforms) stamped.move(key.id, *i);
            if (key.kind == KeyKind::kClasses) stamped.set_classes(*i);
        }
        if (resolved) {
            after = kf->after_item;
            from_kf = true;
        } else {
            stamped.reset();
        }
    }
    for (size_t i : items) {
        const Entry& e = items_[i].entry;
        if (from_kf && e.item <= after) continue;
        if (e.flags & kFlagStatic) {
            if (e.flags & kFlagReset) stamped.reset();
            continue;
        }
        if (e.stamp[t] > value) break;
        apply(stamped, i);
    }
    SceneState r = combine(statics, stamped);
    r.used_keyframe = from_kf;
    return r;
}

SceneState Recording::scene_state_by_replay(uint16_t scene, int t, int64_t value) const {
    build_caches();
    const auto& items = by_scene_[scene];
    SceneLayer statics, stamped;
    size_t last_static_reset = 0;
    bool any_static_reset = false;
    for (size_t i : items) {
        const Entry& e = items_[i].entry;
        if (e.flags & kFlagReset) statics.reset();
        if (e.flags & kFlagStatic) {
            apply(statics, i);
            if (e.flags & kFlagReset) {
                last_static_reset = i;
                any_static_reset = true;
            }
        }
    }
    std::vector<std::pair<int64_t, size_t>> order;
    if (t >= 0 && t < (int)kMaxTimelines)
        for (size_t i : items) {
            const Entry& e = items_[i].entry;
            if (e.flags & kFlagStatic) continue;
            if (any_static_reset && i < last_static_reset) continue;
            if (e.stamp[t] == kStampAbsent || e.stamp[t] > value) continue;
            order.emplace_back(e.stamp[t], i);
        }
    std::sort(order.begin(), order.end());
    for (const auto& p : order) apply(stamped, p.second);
    return combine(statics, stamped);
}

const std::vector<std::pair<int64_t, size_t>>& Recording::sorted_items(uint16_t ch, int t) const {
    build_caches();
    // Keys of scenes are kept apart from those of single channels by a high bit of t.
    const ChannelDef* c = channel(ch);
    const bool scene = c && c->role == "scene_control";
    auto key = std::make_pair(ch, scene ? t | 0x100 : t);
    auto it = sorted_.find(key);
    if (it != sorted_.end()) return it->second;
    std::vector<std::pair<int64_t, size_t>> v;
    if (t >= 0 && t < (int)kMaxTimelines)
        for (size_t i : scene ? by_scene_[ch] : by_channel_[ch]) {
            const Entry& e = items_[i].entry;
            if (!(e.flags & kFlagStatic) && e.stamp[t] != kStampAbsent) v.emplace_back(e.stamp[t], i);
        }
    std::sort(v.begin(), v.end());
    return sorted_.emplace(key, std::move(v)).first->second;
}

TimelineRange Recording::range(int t) const {
    auto it = ranges_.find(t);
    if (it != ranges_.end()) return it->second;
    TimelineRange r;
    if (t >= 0 && t < (int)kMaxTimelines)
        for (const auto& item : items_) {
            const Entry& e = item.entry;
            if ((e.flags & kFlagStatic) || e.stamp[t] == kStampAbsent) continue;
            if (r.empty || e.stamp[t] < r.min) r.min = e.stamp[t];
            if (r.empty || e.stamp[t] > r.max) r.max = e.stamp[t];
            r.empty = false;
        }
    ranges_[t] = r;
    return r;
}

CursorState Recording::state_at(int t, int64_t value) const {
    CursorState s;
    for (const auto& c : channels_) {
        if (c.role == "view") s.views[c.id] = latest_at(c.id, t, value);
        if (c.role == "scene_control") s.scenes[c.id] = scene_state(c.id, t, value);
    }
    return s;
}

std::optional<int64_t> Recording::first_position(uint16_t ch, int t) const {
    const auto& v = sorted_items(ch, t);
    if (v.empty()) return std::nullopt;
    return v.front().first;
}

std::optional<int64_t> Recording::step(int t, int64_t value, int count, const std::vector<uint16_t>& channels) const {
    if (count == 0 || t < 0 || t >= (int)kMaxTimelines) return std::nullopt;
    std::vector<uint16_t> chans = channels;
    if (chans.empty())
        for (const auto& c : channels_)
            if (c.role == "view" || c.role == "scene_control") chans.push_back(c.id);
    std::vector<const std::vector<std::pair<int64_t, size_t>>*> lists;
    for (uint16_t ch : chans) lists.push_back(&sorted_items(ch, t));
    int64_t pos = value;
    const int steps = count > 0 ? count : -count;
    for (int k = 0; k < steps && k < 1000; ++k) {
        std::optional<int64_t> best;
        for (const auto* l : lists) {
            if (count > 0) {
                // The first stamp greater than pos.
                auto it = std::upper_bound(l->begin(), l->end(), std::make_pair(pos, SIZE_MAX));
                if (it != l->end() && (!best || it->first < *best)) best = it->first;
            } else {
                // The last stamp smaller than pos.
                auto it = std::lower_bound(l->begin(), l->end(), std::make_pair(pos, (size_t)0));
                if (it != l->begin() && (!best || (it - 1)->first > *best)) best = (it - 1)->first;
            }
        }
        if (!best) return std::nullopt;
        pos = *best;
    }
    return pos;
}

std::optional<int64_t> Recording::switch_timeline(int from, int64_t value, int to) const {
    if (from < 0 || from >= (int)kMaxTimelines || to < 0 || to >= (int)kMaxTimelines) return std::nullopt;
    auto it = all_sorted_.find(from);
    if (it == all_sorted_.end()) {
        std::vector<std::pair<int64_t, size_t>> v;
        for (size_t i = 0; i < items_.size(); ++i) {
            const Entry& e = items_[i].entry;
            if (!(e.flags & kFlagStatic) && e.stamp[from] != kStampAbsent) v.emplace_back(e.stamp[from], i);
        }
        std::sort(v.begin(), v.end());
        it = all_sorted_.emplace(from, std::move(v)).first;
    }
    const auto& v = it->second;
    auto pos = std::upper_bound(v.begin(), v.end(), std::make_pair(value, SIZE_MAX));
    if (pos == v.begin()) return std::nullopt;
    const int64_t s = items_[(pos - 1)->second].entry.stamp[to];
    if (s == kStampAbsent) return std::nullopt;
    return s;
}

std::vector<size_t> Recording::between(uint16_t ch, int t, int64_t lo, int64_t hi) const {
    build_caches();
    std::vector<std::pair<int64_t, size_t>> v;
    if (t < 0 || t >= (int)kMaxTimelines) return {};
    const ChannelDef* c = channel(ch);
    const auto& list = c && c->role == "scene_control" ? by_scene_[ch] : by_channel_[ch];
    for (size_t i : list) {
        const Entry& e = items_[i].entry;
        if ((e.flags & kFlagStatic) || e.stamp[t] == kStampAbsent) continue;
        if (e.stamp[t] > lo && e.stamp[t] <= hi) v.emplace_back(e.stamp[t], i);
    }
    std::sort(v.begin(), v.end());
    std::vector<size_t> out;
    for (const auto& p : v) out.push_back(p.second);
    return out;
}

}  // namespace caliper_rec
