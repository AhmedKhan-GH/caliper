#include "recording/recorder.h"

#include "caliper/live_net.h"
#include "recording/segment_reader.h"
#include "recording/thinning.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <cstdio>
#include <random>

namespace caliper_rec {

using caliper_net::Json;

namespace {

bool fail(std::string* err, RecorderError* code, RecorderError c, const std::string& why) {
    if (err) *err = why;
    if (code) *code = c;
    return false;
}

std::string random_uid() {
    std::random_device rd;
    std::string s;
    char buf[9];
    for (int i = 0; i < 4; ++i) {
        std::snprintf(buf, sizeof buf, "%08x", (unsigned)rd());
        s += buf;
    }
    return s;
}

Json timelines_json(const std::vector<TimelineDecl>& tls) {
    Json a = Json::array();
    for (const auto& t : tls) {
        Json o = Json::object();
        o.set("name", t.name);
        o.set("kind", t.kind);
        o.set("epoch", t.epoch);
        a.push(std::move(o));
    }
    return a;
}

const char* sync_name(SyncMode m) {
    switch (m) {
        case SyncMode::kInterval: return "interval";
        case SyncMode::kCommit: return "commit";
        default: return "none";
    }
}

}  // namespace

std::unique_ptr<Recorder> Recorder::create(const RecorderOptions& options, std::string* err, RecorderError* code) {
    if (code) *code = RecorderError::kNone;
    std::unique_ptr<Recorder> r(new Recorder());
    r->opt_ = options;
    if (!r->start(err, code)) return nullptr;
    return r;
}

Recorder::~Recorder() {
    if (!closed_) close(nullptr);
}

int64_t Recorder::now() const {
    if (opt_.clock) return opt_.clock();
    return (int64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

uint64_t Recorder::segment_limit() const {
    if (opt_.segment_limit) return opt_.segment_limit;
    return std::min<uint64_t>(1ull << 30, opt_.budget / 4);
}

void Recorder::note(const std::string& line) {
    if (noted_.insert(line).second) stats_.status.push_back(line);
}

bool Recorder::start(std::string* err, RecorderError* code) {
    const std::string& p = opt_.path;
    if (p.size() <= 5 || p.compare(p.size() - 5, 5, ".mcap") != 0)
        return fail(err, code, RecorderError::kBadPath, "caliper: a recording's path ends with .mcap: " + p);
    if (path_exists(p)) return fail(err, code, RecorderError::kExists, "caliper: the recording exists: " + p);
    if (opt_.sync == SyncMode::kInterval && !(opt_.sync_seconds >= 0.1 && opt_.sync_seconds <= 3600.0))
        return fail(err, code, RecorderError::kBadPath, "caliper: sync is from 0.1 to 3,600 seconds");
    uid_ = opt_.uid.empty() ? random_uid() : opt_.uid;
    started_ns_ = now();
    last_commit_ns_ = started_ns_;
    timelines_ = {TimelineDecl{"step", "sequence", false}, TimelineDecl{"time", "time", true}};
    builder_ = IndexBuilder(opt_.keyframes);
    horizon_ = std::max<uint32_t>(1, opt_.horizon);
    stats_.horizon = horizon_;
    return open_segment(0, err, code);
}

std::string Recorder::segment_path(uint32_t n) const {
    return folder_ ? join_path(opt_.path, segment_file_name(n)) : opt_.path;
}

mcap::Metadata Recorder::segment_metadata(uint32_t n, uint64_t first_item) const {
    mcap::Metadata m;
    m.name = "caliper.segment";
    Json settings = Json::object();
    settings.set("budget", opt_.budget);
    settings.set("horizon", (uint64_t)opt_.horizon);
    settings.set("sync", sync_name(opt_.sync));
    if (opt_.sync == SyncMode::kInterval) settings.set("sync_seconds", opt_.sync_seconds);
    settings.set("full", opt_.full);
    settings.set("segment_limit", segment_limit());
    if (opt_.settings.is_object())
        for (const auto& kv : opt_.settings.members()) settings.set(kv.first, kv.second);
    m.metadata = {
        {"uid", uid_},
        {"segment", std::to_string(n)},
        {"first_item", std::to_string(first_item)},
        {"started_unix_ns", std::to_string(started_ns_)},
        {"session", opt_.session.dump()},
        {"recorder", opt_.software.empty() ? opt_.recorder : opt_.recorder + " " + opt_.software},
        {"title", opt_.title},
        {"wire_protocol", "3.2"},
        {"timelines", timelines_json(timelines_).dump()},
        {"views", views_.dump()},
        {"settings", settings.dump()},
    };
    return m;
}

bool Recorder::open_segment(uint32_t n, std::string* err, RecorderError* code) {
    SegmentOptions so;
    so.path = segment_path(n);
    so.library = "caliper recorder" + (opt_.software.empty() ? std::string() : " " + opt_.software);
    so.schemas = schemas_;
    so.channels = mcap_channels_;
    so.segment_meta = segment_metadata(n, next_item_);
    so.zstd_level = opt_.zstd_level;
    so.chunk_bytes = opt_.chunk_bytes;
    so.large_frame = opt_.large_frame;
    so.align = opt_.align;
    so.lock = !folder_;
    so.full_sync = opt_.full;
    so.syncs = &syncs_;
    std::unique_ptr<SegmentWriter> w(new SegmentWriter());
    bool locked = false;
    std::string why;
    if (!w->open(so, &locked, &why)) {
        if (locked)
            return fail(err, code, RecorderError::kLocked,
                        "caliper: recording is locked by another writer: " + opt_.path);
        if (path_exists(so.path) && n == 0)
            return fail(err, code, RecorderError::kExists, "caliper: the recording exists: " + opt_.path);
        return fail(err, code, RecorderError::kIo, "caliper: cannot write " + so.path + ": " + why);
    }
    seg_ = std::move(w);
    seg_no_ = n;
    seg_first_item_ = next_item_;
    seg_index_ = SegmentIndex();
    delta_ = SegmentIndex();
    delta_first_chunk_ = 0;
    listed_channels_.clear();
    listed_entities_ = 0;
    return true;
}

uint16_t Recorder::schema_for(const std::string& kind) {
    auto it = schema_ids_.find(kind);
    if (it != schema_ids_.end()) return it->second;
    const uint16_t id = (uint16_t)(schemas_.size() + 1);
    schemas_.push_back(schema_for_kind(kind, id));
    schema_ids_[kind] = id;
    seg_->add_schema(schemas_.back());
    return id;
}

uint16_t Recorder::make_channel(ChannelDef def) {
    def.id = (uint16_t)(channels_.size() + 1);
    const uint16_t sid = schema_for(def.kind);
    mcap_channels_.push_back(def.to_mcap(sid));
    seg_->add_channel(mcap_channels_.back());
    channel_keys_[std::make_tuple(def.role, def.view, def.path, def.part)] = def.id;
    builder_.add_channel(def, nullptr);
    channels_.push_back(std::move(def));
    ordinals_.push_back(0);
    return channels_.back().id;
}

uint16_t Recorder::channel_for(const FrameInfo& info, std::string* err) {
    auto find = [&](const std::string& role, const std::string& view, const std::string& path,
                    const std::string& part) -> uint16_t {
        auto it = channel_keys_.find(std::make_tuple(role, view, path, part));
        return it == channel_keys_.end() ? 0 : it->second;
    };
    auto room = [&](size_t needed) {
        if (channels_.size() + needed <= 65535) return true;
        ++stats_.dropped_channels;
        note("65,535 channels reached: no new entity part is recorded");
        if (err) *err = "caliper: a recording holds at most 65,535 channels";
        return false;
    };
    switch (info.item) {
        case ItemKind::kViews:
        case ItemKind::kControls: {
            const std::string topic = info.item == ItemKind::kViews ? "caliper/views" : "caliper/controls";
            if (uint16_t id = find("session", "", topic, "")) return id;
            if (!room(1)) return 0;
            ChannelDef d;
            d.topic = topic;
            d.kind = "session";
            d.role = "session";
            d.path = topic;   // the key only; a session channel has no caliper.path
            const uint16_t id = make_channel(d);
            channels_[id - 1].path.clear();
            channel_keys_[std::make_tuple(std::string("session"), std::string(), topic, std::string())] = id;
            return id;
        }
        case ItemKind::kSnapshot:
        case ItemKind::kSeries:
        case ItemKind::kText: {
            const std::string kind = kind_name(info.kind);
            if (uint16_t id = find("view", info.view, "", "")) {
                if (channels_[id - 1].kind != kind) {
                    if (err) *err = "view '" + info.view + "' changed its kind to " + kind;
                    return 0;
                }
                return id;
            }
            if (!room(1)) return 0;
            ChannelDef d;
            d.topic = info.view;
            d.kind = kind;
            d.role = "view";
            d.view = info.view;
            return make_channel(d);
        }
        default: break;
    }
    // Scenes.
    uint16_t scene = find("scene_control", info.view, "", "");
    if (!scene) {
        if (!room(info.item == ItemKind::kSceneUpdate ? 2 : 1)) return 0;
        ChannelDef d;
        d.topic = info.view;
        d.kind = "scene";
        d.role = "scene_control";
        d.view = info.view;
        scene = make_channel(d);
    }
    if (info.item != ItemKind::kSceneUpdate) return scene;
    if (uint16_t id = find("scene_part", info.view, info.path, info.part)) return id;
    if (!room(1)) return 0;
    ChannelDef d;
    d.topic = info.path.empty() ? info.view + "#" + info.part : info.view + "/" + info.path + "#" + info.part;
    d.kind = "scene";
    d.role = "scene_part";
    d.view = info.view;
    d.path = info.path;
    d.part = info.part;
    d.scene_channel = scene;
    return make_channel(d);
}

bool Recorder::record(const uint8_t* frame, size_t n, int64_t receive_unix_ns, std::string* err,
                      RecorderError* code) {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    if (code) *code = RecorderError::kNone;
    if (closed_) return fail(err, code, RecorderError::kClosed, "caliper: the recorder is closed");
    FrameInfo info;
    std::string why;
    if (!describe_frame(frame, n, &info, &why)) {
        ++stats_.refused;
        return fail(err, code, RecorderError::kFrame, "caliper: frame not recorded: " + why);
    }
    if (info.item == ItemKind::kViews) {
        if (info.has_timelines) {
            session_has_timelines_ = true;
            const size_t common = std::min(info.timelines.size(), timelines_.size());
            for (size_t t = 0; t < common; ++t)
                if (!(info.timelines[t] == timelines_[t])) {
                    ++stats_.refused;
                    return fail(err, code, RecorderError::kFrame,
                                "caliper: frame not recorded: VIEWS changes timeline " + std::to_string(t));
                }
            for (size_t t = common; t < info.timelines.size(); ++t) timelines_.push_back(info.timelines[t]);
        }
        Json list = Json::array();
        for (const auto& v : info.views) {
            Json o = Json::object();
            o.set("id", v.id);
            o.set("name", v.name);
            o.set("kind", v.kind);
            list.push(std::move(o));
        }
        views_ = std::move(list);
    }
    if (opt_.limit_bytes && closed_bytes_ + seg_->bytes_written() + seg_->open_chunk_bytes() + n + 4096 >
                                opt_.limit_bytes) {
        ++stats_.dropped_limit;
        note("the hard limit of " + std::to_string(opt_.limit_bytes) + " bytes is reached: frames are dropped");
        return fail(err, code, RecorderError::kLimit, "caliper: the recording reached its hard limit");
    }
    if (snapshots_stopped_ && !(info.flags & kFlagStatic) &&
        (info.item == ItemKind::kSnapshot || info.item == ItemKind::kSceneUpdate)) {
        ++stats_.dropped_budget;
        return fail(err, code, RecorderError::kLimit, "caliper: the recording's budget is spent on what is never thinned");
    }
    const uint16_t channel = channel_for(info, &why);
    if (!channel) {
        ++stats_.refused;
        return fail(err, code, RecorderError::kLimit, "caliper: frame not recorded: " + why);
    }

    // Its stamp and its times.
    Entry e;
    e.item = next_item_;
    e.channel = channel;
    e.type = info.type;
    e.flags = info.flags;
    e.ordinal = ordinals_[channel - 1];
    e.len = (uint32_t)n;
    int64_t log_time;
    const bool is_static = (info.flags & kFlagStatic) != 0;
    if (!is_static && !info.stamp.empty()) {
        if (info.stamp.size() > timelines_.size()) note("stamps name more timelines than VIEWS declared");
        const size_t T = std::min(info.stamp.size(), timelines_.size());
        for (size_t t = 0; t < T; ++t) e.stamp[t] = info.stamp[t];
    } else if (!is_static) {
        e.flags |= kFlagUnstamped;
    }
    if (is_static) {
        log_time = started_ns_;
    } else if (e.stamp[1] != kStampAbsent) {
        log_time = e.stamp[1];
        if (!have_time_ || log_time > newest_time_) newest_time_ = log_time;
        have_time_ = true;
    } else {
        log_time = session_has_timelines_ && have_time_ ? newest_time_ : receive_unix_ns;
        if (e.flags & kFlagUnstamped) e.stamp[1] = log_time;
    }

    if (opt_.sync == SyncMode::kCommit && n >= opt_.large_frame && seg_->open_chunk_bytes() > 0 &&
        !commit(err))
        return false;
    const uint32_t chunks_before = seg_->chunk_count();
    mcap::MessageHeader h;
    h.channel_id = channel;
    h.sequence = e.ordinal;
    h.log_time = (uint64_t)std::max<int64_t>(0, log_time);
    h.publish_time = (uint64_t)std::max<int64_t>(0, receive_unix_ns);
    Placement at;
    if (!seg_->add_message(h, frame, n, info.largest_offset, &at, &why))
        return fail(err, code, RecorderError::kIo, "caliper: cannot write " + seg_->path() + ": " + why);
    e.chunk = at.chunk;
    e.offset = at.offset;

    IndexBuilder::Added added;
    builder_.add(e, channels_[channel - 1], info, timelines_.size(), log_time, &added);
    for (const auto& x : added.transforms) {
        seg_index_.transforms.push_back(x);
        delta_.transforms.push_back(x);
    }
    if (added.has_keyframe) {
        seg_index_.keyframes.push_back(added.keyframe);
        delta_.keyframes.push_back(added.keyframe);
    }
    seg_index_.entries.push_back(e);
    delta_.entries.push_back(e);
    ++ordinals_[channel - 1];
    ++next_item_;
    ++stats_.items;
    dirty_ = true;

    if (opt_.sync == SyncMode::kCommit && seg_->chunk_count() != chunks_before && !commit(err)) return false;
    return tick(err);
}

bool Recorder::tick(std::string* err) {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    if (closed_) return true;
    if (!dirty_) return true;
    const double interval = opt_.sync == SyncMode::kInterval ? opt_.sync_seconds : 1.0;
    const int64_t t = now();
    // A wall clock that stepped back would otherwise hold commits back until it
    // caught up again: the cadence restarts from the new time.
    if (t < last_commit_ns_) last_commit_ns_ = t;
    if ((double)(t - last_commit_ns_) < interval * 1e9) return true;
    return commit(err);
}

bool Recorder::commit(std::string* err) {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    if (closed_) return fail(err, nullptr, RecorderError::kClosed, "caliper: the recorder is closed");
    last_commit_ns_ = now();
    if (!dirty_) return true;
    std::string why;
    if (!seg_->close_chunk(&why)) return fail(err, nullptr, RecorderError::kIo, "caliper: " + why);
    if (opt_.sync != SyncMode::kNone && !seg_->sync(&why))
        return fail(err, nullptr, RecorderError::kIo, "caliper: " + why);
    // The delta: what this commit adds, with the definitions this segment's
    // deltas have not listed yet.
    delta_.final = false;
    delta_.segment = seg_no_;
    delta_.uid = uid_;
    delta_.timelines = timelines_;
    delta_.first_entry = delta_.entries.empty() ? next_item_ : delta_.entries.front().item;
    delta_.first_chunk = delta_first_chunk_;
    delta_.chunk_offsets.clear();
    const auto& cis = seg_->chunk_indexes();
    for (size_t c = delta_first_chunk_; c < cis.size(); ++c) delta_.chunk_offsets.push_back(cis[c].chunk_start_offset);
    delta_.channels.clear();
    for (const auto& c : channels_)
        if (listed_channels_.insert(c.id).second) delta_.channels.push_back(c);
    const auto& ents = builder_.entities();
    delta_.entities.assign(ents.begin() + (long)listed_entities_, ents.end());
    listed_entities_ = ents.size();
    std::vector<uint8_t> data;
    if (!encode_index(delta_, &data, &why)) return fail(err, nullptr, RecorderError::kIo, "caliper: " + why);
    const uint64_t t = (uint64_t)std::max<int64_t>(0, have_time_ ? newest_time_ : started_ns_);
    if (!seg_->add_attachment(kIndexDeltaName, kIndexMediaType, t, data, &why))
        return fail(err, nullptr, RecorderError::kIo, "caliper: " + why);
    ++stats_.commits;
    dirty_ = false;
    delta_ = SegmentIndex();
    delta_first_chunk_ = seg_->chunk_count();
    if (seg_->bytes_written() >= segment_limit() && !roll_over(err)) return false;
    return enforce_budget(err);
}

SegmentOptions Recorder::writer_template() const {
    SegmentOptions so;
    so.library = "caliper recorder" + (opt_.software.empty() ? std::string() : " " + opt_.software);
    so.schemas = schemas_;
    so.channels = mcap_channels_;
    so.zstd_level = opt_.zstd_level;
    so.chunk_bytes = opt_.chunk_bytes;
    so.large_frame = opt_.large_frame;
    so.align = opt_.align;
    so.full_sync = opt_.full;
    so.syncs = const_cast<SyncCounter*>(&syncs_);
    return so;
}

bool Recorder::over_budget() const {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    return folder_ && !closed_ && closed_bytes_ + seg_->bytes_written() >= opt_.budget;
}

bool Recorder::closed() const {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    return closed_;
}

bool Recorder::plan_compaction(CompactionJob* job) {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    // Each pass of this loop takes a step that needs no rewrite or returns one
    // that does; the horizon only falls and the snapshots only stop, so it ends.
    for (int guard = 0; guard < 64; ++guard) {
        if (!folder_ || closed_) return false;
        const uint64_t total = closed_bytes_ + seg_->bytes_written();
        if (total < opt_.budget) return false;
        *job = CompactionJob();
        job->horizon = horizon_;
        job->counts = ordinals_;
        job->writer = writer_template();
        // 1. A sweep thins each closed segment once, oldest first, at the current horizon.
        if (sweep_next_ < seg_no_) {
            job->kind = CompactionJob::Kind::kThin;
            job->segments = {sweep_next_};
            job->paths = {segment_path(sweep_next_)};
            ++sweep_next_;
            note("the budget was reached: closed segments are compacted with thinning");
            return true;
        }
        // The sweep ended above the budget: the next step, then a new sweep.
        sweep_next_ = 0;
        // 2. A smaller horizon while above three quarters of the budget, down to 16.
        if (total > opt_.budget / 4 * 3 && horizon_ > 16) {
            horizon_ = std::max<uint32_t>(16, horizon_ / 2);
            stats_.horizon = horizon_;
            note("the horizon was halved to " + std::to_string(horizon_));
            continue;
        }
        // 3. Decimating series and dropping text lines need new frames, which the 3.2 codec
        // writes: not built.
        // 4. The snapshots and scene updates of the oldest closed segment that holds any.
        if (!snapshots_stopped_) {
            job->kind = CompactionJob::Kind::kDropOldest;
            for (uint32_t k = 0; k < seg_no_; ++k) {
                job->segments.push_back(k);
                job->paths.push_back(segment_path(k));
            }
            return true;
        }
        return false;
    }
    return false;
}

bool Recorder::run_compaction(CompactionJob* job, std::string* err) {
    job->changed = false;
    std::string why;
    for (size_t c = 0; c < job->paths.size() && c < 65536; ++c) {
        const std::string& path = job->paths[c];
        auto reader = SegmentReader::open(path, SegmentReader::Options(), &why);
        if (!reader || !reader->complete())
            return fail(err, nullptr, RecorderError::kIo, "caliper: cannot compact " + path + ": " + why);
        const uint64_t h = job->horizon;
        const std::vector<uint32_t>& counts = job->counts;
        std::function<bool(const Entry&)> drop;
        if (job->kind == CompactionJob::Kind::kThin)
            drop = [&](const Entry& e) {
                return thinnable(e) && e.channel >= 1 && e.channel <= counts.size() &&
                       !thinning_keeps(e.ordinal, counts[e.channel - 1], h);
            };
        else
            drop = [](const Entry& e) { return thinnable(e); };
        uint64_t dropped = 0;
        for (const Entry& e : reader->index().entries) dropped += drop(e) ? 1 : 0;
        if (dropped == 0) continue;   // nothing to remove here: the next candidate, if any

        const std::string tmp = path + ".tmp";
        if (path_exists(tmp)) remove_file(tmp, nullptr);
        SegmentOptions so = job->writer;
        so.path = tmp;
        so.segment_meta = reader->segment_meta();
        so.lock = false;
        SegmentWriter w;
        if (!w.open(so, nullptr, &why)) return fail(err, nullptr, RecorderError::kIo, "caliper: " + why);
        SegmentIndex fin = reader->index();
        fin.entries.clear();
        uint64_t last_time = 0;
        bool ok = true;
        for (const Entry& e : reader->index().entries) {
            if (drop(e)) continue;
            FrameRef f;
            FrameInfo info;
            Placement at;
            mcap::MessageHeader mh;
            if (!reader->frame(e, &f, &why) || !describe_frame(f.data, f.size, &info, &why)) {
                ok = false;
                break;
            }
            // The message's own header lies just before its frame.
            const uint8_t* m = f.data - mcap::kMessageFields;
            std::memcpy(&mh.channel_id, m, 2);
            std::memcpy(&mh.sequence, m + 2, 4);
            std::memcpy(&mh.log_time, m + 6, 8);
            std::memcpy(&mh.publish_time, m + 14, 8);
            if (!w.add_message(mh, f.data, f.size, info.largest_offset, &at, &why)) {
                ok = false;
                break;
            }
            Entry n = e;
            n.chunk = at.chunk;
            n.offset = at.offset;
            fin.entries.push_back(n);
            last_time = std::max(last_time, mh.log_time);
        }
        std::vector<uint8_t> data;
        ok = ok && w.close_chunk(&why);
        if (ok) {
            fin.chunk_offsets.clear();
            for (const auto& ci : w.chunk_indexes()) fin.chunk_offsets.push_back(ci.chunk_start_offset);
            ok = encode_index(fin, &data, &why);
        }
        mcap::Metadata end;
        end.name = "caliper.segment_end";
        end.metadata = {{"next", reader->next_segment()}};
        const bool has_end = reader->has_segment_end();
        job->old_size = reader->file_size();
        reader.reset();
        // The rewritten segment is synced before it replaces the old one, whatever the
        // sync mode, so that a crash leaves one or the other whole.
        ok = ok && w.finish(&data, has_end ? &end : nullptr, last_time, true, &why);
        if (!ok) {
            w.abandon();
            remove_file(tmp, nullptr);
            return fail(err, nullptr, RecorderError::kIo, "caliper: cannot compact " + path + ": " + why);
        }
        job->new_size = w.bytes_written();
        w.abandon();
        job->changed = true;
        job->segment = job->segments[c];
        job->tmp = tmp;
        job->kept = fin.entries.size();
        job->dropped = dropped;
        return true;
    }
    return true;
}

bool Recorder::finish_compaction(CompactionJob* job, std::string* err) {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    if (!job->changed) {
        if (job->kind == CompactionJob::Kind::kDropOldest && !snapshots_stopped_) {
            // 5. What is never thinned fills the budget: snapshots and scene updates stop.
            snapshots_stopped_ = true;
            note("series, text and the items never thinned fill the budget: snapshots and scene updates are no "
                 "longer recorded");
        }
        return true;
    }
    if (job->kind == CompactionJob::Kind::kDropOldest)
        note("the oldest snapshots and scene updates were dropped: the recording starts later");
    std::string why;
    const std::string path = segment_path(job->segment);
    if (closed_ || !rename_path(job->tmp, path, &why) || !sync_dir(opt_.path, &syncs_, &why)) {
        remove_file(job->tmp, nullptr);
        return fail(err, nullptr, RecorderError::kIo, "caliper: cannot compact " + path + ": " + why);
    }
    closed_bytes_ = closed_bytes_ - job->old_size + job->new_size;
    written_ += job->new_size;
    ManifestSegment& ms = manifest_.segments[job->segment];
    ms.bytes = job->new_size;
    ms.items = job->kept;
    ++ms.compactions;
    ++stats_.compactions;
    stats_.thinned += job->dropped;
    return write_manifest(err);
}

bool Recorder::enforce_budget(std::string* err) {
    if (opt_.compaction != CompactionMode::kInline) return true;
    // Inline: at most one segment rewritten per commit point; steps that rewrite
    // nothing go on to the next, within one sweep and one escalation.
    for (int guard = 0; guard < 65536 + 8; ++guard) {
        CompactionJob job;
        if (!plan_compaction(&job)) return true;
        if (!run_compaction(&job, err)) return false;
        const bool changed = job.changed;
        if (!finish_compaction(&job, err)) return false;
        if (changed) return true;
    }
    return true;
}

SegmentIndex Recorder::final_index() const {
    SegmentIndex f = seg_index_;
    f.final = true;
    f.segment = seg_no_;
    f.uid = uid_;
    f.timelines = timelines_;
    f.first_entry = seg_first_item_;
    f.first_chunk = 0;
    f.chunk_offsets.clear();
    for (const auto& ci : seg_->chunk_indexes()) f.chunk_offsets.push_back(ci.chunk_start_offset);
    f.channels = channels_;
    f.entities = builder_.entities();
    return f;
}

bool Recorder::finish_segment(const mcap::Metadata* segment_end, std::string* err) {
    std::string why;
    // The open chunk closes first, so that the final index lists it.
    if (!seg_->close_chunk(&why)) return fail(err, nullptr, RecorderError::kIo, "caliper: " + why);
    std::vector<uint8_t> data;
    if (!encode_index(final_index(), &data, &why)) return fail(err, nullptr, RecorderError::kIo, "caliper: " + why);
    const uint64_t t = (uint64_t)std::max<int64_t>(0, have_time_ ? newest_time_ : started_ns_);
    if (!seg_->finish(&data, segment_end, t, opt_.sync != SyncMode::kNone, &why))
        return fail(err, nullptr, RecorderError::kIo, "caliper: cannot finish " + seg_->path() + ": " + why);
    closed_bytes_ += seg_->bytes_written();
    written_ += seg_->bytes_written();
    ++stats_.commits;
    dirty_ = false;
    return true;
}

bool Recorder::write_manifest(std::string* err) {
    ++manifest_.generation;
    std::string why;
    if (!replace_file(join_path(opt_.path, kManifestName), manifest_.to_json(), &syncs_, &why))
        return fail(err, nullptr, RecorderError::kIo, "caliper: " + why);
    return true;
}

bool Recorder::roll_over(std::string* err) {
    std::string why;
    mcap::Metadata end;
    end.name = "caliper.segment_end";
    end.metadata = {{"next", segment_file_name(seg_no_ + 1)}};
    const uint64_t items = next_item_ - seg_first_item_;
    if (!finish_segment(&end, err)) return false;
    const uint64_t bytes = seg_->bytes_written();
    if (!folder_) {
        // The single file becomes the first segment of a folder of the same name.
        const std::string tmp = opt_.path + ".tmp";
        const std::string parent = parent_dir(opt_.path);
        if (!make_directory(tmp, &why)) return fail(err, nullptr, RecorderError::kIo, "caliper: " + why);
        File lock;
        bool busy = false;
        if (!File::open_lock_file(join_path(tmp, kLockName), &lock, &why) || !lock.try_lock(&busy, &why))
            return fail(err, nullptr, RecorderError::kIo, "caliper: cannot lock " + tmp + ": " + why);
        manifest_ = Manifest();
        manifest_.uid = uid_;
        manifest_.created_unix_ns = (uint64_t)std::max<int64_t>(0, started_ns_);
        Json config = Json::object();
        config.set("budget", opt_.budget);
        config.set("horizon", (uint64_t)opt_.horizon);
        config.set("segment_limit", segment_limit());
        config.set("sync", sync_name(opt_.sync));
        config.set("full", opt_.full);
        manifest_.config = config;
        manifest_.segments.push_back(ManifestSegment{segment_file_name(0), "closed", bytes, 0, items, false, 0});
        ++manifest_.generation;
        if (!replace_file(join_path(tmp, kManifestName), manifest_.to_json(), &syncs_, &why) ||
            !rename_path(opt_.path, join_path(tmp, segment_file_name(0)), &why) || !sync_dir(tmp, &syncs_, &why) ||
            !rename_path(tmp, opt_.path, &why) || !sync_dir(parent, &syncs_, &why))
            return fail(err, nullptr, RecorderError::kIo, "caliper: the roll-over failed: " + why);
        lock_ = std::move(lock);   // LOCK now holds the writer's lock; the file's own lock goes
        seg_->abandon();
        folder_ = true;
    } else {
        ManifestSegment& s = manifest_.segments.back();
        s.state = "closed";
        s.bytes = bytes;
        s.items = items;
        seg_->abandon();
    }
    RecorderError code = RecorderError::kNone;
    if (!open_segment(seg_no_ + 1, err, &code)) return false;
    manifest_.segments.push_back(ManifestSegment{segment_file_name(seg_no_), "open", 0, next_item_, 0, false, 0});
    return write_manifest(err);
}

bool Recorder::close(std::string* err) {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    if (closed_) return true;
    closed_ = true;
    if (!seg_) return true;
    const uint64_t items = next_item_ - seg_first_item_;
    bool ok = finish_segment(nullptr, err);
    if (ok && folder_) {
        ManifestSegment& s = manifest_.segments.back();
        s.state = "closed";
        s.bytes = seg_->bytes_written();
        s.items = items;
        ok = write_manifest(err);
    }
    seg_->abandon();
    lock_.close();
    return ok;
}

void Recorder::crash_for_tests() {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    closed_ = true;
    if (seg_) {
        written_ += seg_->bytes_written();
        seg_->abandon();
    }
    lock_.close();
}

RecorderStats Recorder::stats() const {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    RecorderStats s = stats_;
    s.bytes = closed_bytes_ + (seg_ && !closed_ ? seg_->bytes_written() : 0);
    if (closed_) s.bytes = closed_bytes_;
    s.written = written_ + (seg_ && !closed_ ? seg_->bytes_written() : 0);
    s.segments = seg_no_ + 1;
    s.file_syncs = syncs_.file_syncs.load();
    s.dir_syncs = syncs_.dir_syncs.load();
    return s;
}

}  // namespace caliper_rec
