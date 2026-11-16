#include "recording/segment_reader.h"

#include "net/json.h"
#include "net/wire.h"
#include "recording/crc32.h"
#include "recording/frame_info.h"
#include "recording/index_builder.h"
#include "recording/zstd_codec.h"

#include <algorithm>
#include <cstring>
#include <set>

namespace caliper_rec {

using caliper_net::Json;

namespace {

bool fail(std::string* err, ReadError* code, ReadError c, const std::string& why) {
    if (err) *err = why;
    if (code) *code = c;
    return false;
}

// The largest record a reader accepts: a chunk of 80 MiB with its head, or an
// index attachment within the budget.
uint64_t record_limit(const ReadLimits& l) { return std::max(l.max_chunk + 4096, l.index_budget + 4096); }

}  // namespace

std::string meta_value(const mcap::Metadata& m, const std::string& key) {
    const std::string* v = m.find(key);
    return v ? *v : std::string();
}

bool SegmentReader::check_chunk(const mcap::ChunkHeader& h, ReadError* code, std::string* why) const {
    if (h.compression != "" && h.compression != "zstd") {
        if (code) *code = ReadError::kUnsupported;
        if (why) *why = "a chunk compressed with '" + h.compression + "', which Caliper does not read (only none and zstd)";
        return false;
    }
    if (h.records_size > opt_.limits.max_chunk || h.uncompressed_size > opt_.limits.max_chunk) {
        if (code) *code = ReadError::kDamaged;
        if (why) *why = "a chunk of more than 80 MiB";
        return false;
    }
    if (h.compression.empty() && h.records_size != h.uncompressed_size) {
        if (code) *code = ReadError::kDamaged;
        if (why) *why = "an uncompressed chunk whose sizes differ";
        return false;
    }
    return true;
}

bool SegmentReader::add_channel(const mcap::Channel& c, std::string* why) {
    auto s = schemas_.find(c.schema_id);
    if (s == schemas_.end()) {
        if (why) *why = "channel " + std::to_string(c.id) + " names an unknown schema " + std::to_string(c.schema_id);
        return false;
    }
    ChannelDef d;
    if (!ChannelDef::from_mcap(c, s->second.name, &d, why)) return false;
    auto it = channel_map_.find(d.id);
    if (it != channel_map_.end()) {
        if (!(it->second == d)) {
            if (why) *why = "two definitions of channel " + std::to_string(d.id);
            return false;
        }
        return true;
    }
    channel_map_[d.id] = d;
    channels_.push_back(d);
    return true;
}

std::unique_ptr<SegmentReader> SegmentReader::open(const std::string& path, const Options& options, std::string* err,
                                                   ReadError* code) {
    if (code) *code = ReadError::kNone;
    std::unique_ptr<SegmentReader> r(new SegmentReader());
    r->path_ = path;
    r->opt_ = options;
    std::string why;
    r->map_ = Mapping::map(path, &why);
    if (!r->map_) {
        fail(err, code, ReadError::kIo, "caliper: cannot read " + path + ": " + why);
        return nullptr;
    }
    const uint8_t* d = r->map_->data();
    const uint64_t n = r->map_->size();
    if (n < mcap::kMagicSize || std::memcmp(d, mcap::kMagic, mcap::kMagicSize) != 0) {
        fail(err, code, ReadError::kNotMcap, "caliper: not a recording: " + path + ": not an MCAP file");
        return nullptr;
    }
    uint64_t pos = mcap::kMagicSize;
    mcap::RecordView rv;
    const mcap::Step st = mcap::next_record(d, n, &pos, &rv, &why, record_limit(options.limits));
    if (st != mcap::Step::kRecord) {
        fail(err, code, ReadError::kEmpty, "caliper: not a recording: " + path + ": it ends before its header");
        return nullptr;
    }
    if (rv.op != mcap::kHeader || !mcap::parse_header(rv, &r->header_, &why)) {
        fail(err, code, ReadError::kDamaged, "caliper: not a recording: " + path + ": no MCAP header");
        return nullptr;
    }
    if (r->header_.profile != kProfile) {
        fail(err, code, ReadError::kForeign,
             "caliper: not a recording: " + path + ": its MCAP profile is '" + r->header_.profile + "', not 'caliper'");
        return nullptr;
    }
    bool usable = false;
    ReadError c = ReadError::kNone;
    if (!r->read_complete(&why, &c, &usable) && usable) {
        fail(err, code, c, "caliper: not a recording: " + path + ": " + why);
        return nullptr;
    }
    if (usable) return r;
    // No valid footer: read up to the last commit point.
    r->schemas_.clear();
    r->channel_map_.clear();
    r->channels_.clear();
    r->chunks_.clear();
    r->index_ = SegmentIndex();
    r->scan_ = ScanState();
    if (!r->scan_more(&why, &c)) {
        fail(err, code, c, "caliper: not a recording: " + path + ": " + why);
        return nullptr;
    }
    if (r->scan_.commit_end == 0) {
        fail(err, code, ReadError::kEmpty,
             "caliper: not a recording: " + path + ": it ends before its first commit point" +
                 (r->scan_.stop_reason.empty() ? std::string() : " (" + r->scan_.stop_reason + ")"));
        return nullptr;
    }
    return r;
}

bool SegmentReader::read_complete(std::string* err, ReadError* code, bool* usable) {
    *usable = false;
    const uint8_t* d = map_->data();
    const uint64_t n = map_->size();
    const uint64_t foot_len = mcap::kRecordHead + 20;
    if (n < 2 * mcap::kMagicSize + foot_len) return true;
    if (std::memcmp(d + n - mcap::kMagicSize, mcap::kMagic, mcap::kMagicSize) != 0) return true;
    const uint64_t foot_at = n - mcap::kMagicSize - foot_len;
    uint64_t pos = foot_at;
    mcap::RecordView rv;
    std::string why;
    if (mcap::next_record(d, n - mcap::kMagicSize, &pos, &rv, &why) != mcap::Step::kRecord || rv.op != mcap::kFooter)
        return true;
    mcap::Footer f;
    if (!mcap::parse_footer(rv, &f, &why)) return true;
    if (f.summary_start < mcap::kMagicSize || f.summary_start > foot_at) return true;
    const uint64_t sum_end = f.summary_offset_start ? f.summary_offset_start : foot_at;
    if (sum_end < f.summary_start || sum_end > foot_at) return true;
    if (f.summary_crc) {
        Crc32 c;
        c.update(d + f.summary_start, (size_t)(foot_at + mcap::kRecordHead + 16 - f.summary_start));
        if (c.value() != f.summary_crc) return true;   // a damaged summary: the scan reads the data instead
    }
    // From here on the footer and the summary are trusted to be what the writer
    // wrote, and every failure is damage.
    *usable = true;
    std::vector<mcap::ChunkIndex> cis;
    std::vector<mcap::AttachmentIndex> ais;
    std::vector<mcap::MetadataIndex> mis;
    std::vector<mcap::Channel> chans;
    pos = f.summary_start;
    for (;;) {
        const mcap::Step s = mcap::next_record(d, sum_end, &pos, &rv, &why);
        if (s == mcap::Step::kEnd) break;
        if (s == mcap::Step::kTruncated) return fail(err, code, ReadError::kDamaged, "the summary: " + why);
        bool ok = true;
        switch (rv.op) {
            case mcap::kSchema: {
                mcap::Schema sc;
                ok = mcap::parse_schema(rv, &sc, &why);
                if (ok) schemas_[sc.id] = sc;
                break;
            }
            case mcap::kChannel: {
                mcap::Channel c;
                ok = mcap::parse_channel(rv, &c, &why);
                if (ok) chans.push_back(std::move(c));
                break;
            }
            case mcap::kChunkIndex: {
                mcap::ChunkIndex ci;
                ok = mcap::parse_chunk_index(rv, &ci, &why);
                if (ok) cis.push_back(std::move(ci));
                break;
            }
            case mcap::kAttachmentIndex: {
                mcap::AttachmentIndex ai;
                ok = mcap::parse_attachment_index(rv, &ai, &why);
                if (ok) ais.push_back(std::move(ai));
                break;
            }
            case mcap::kMetadataIndex: {
                mcap::MetadataIndex mi;
                ok = mcap::parse_metadata_index(rv, &mi, &why);
                if (ok) mis.push_back(std::move(mi));
                break;
            }
            default: break;
        }
        if (!ok) return fail(err, code, ReadError::kDamaged, "the summary: " + why);
    }
    for (const auto& c : chans)
        if (!add_channel(c, &why)) return fail(err, code, ReadError::kForeign, why);

    // The chunks, in order and not overlapping, inside the data section.
    uint64_t prev_end = mcap::kMagicSize;
    for (const auto& ci : cis) {
        if (ci.chunk_start_offset < prev_end || ci.chunk_length > f.summary_start ||
            ci.chunk_start_offset > f.summary_start - ci.chunk_length)
            return fail(err, code, ReadError::kDamaged, "a chunk index out of order or outside the data section");
        uint64_t p = ci.chunk_start_offset;
        if (mcap::next_record(d, f.summary_start, &p, &rv, &why) != mcap::Step::kRecord || rv.op != mcap::kChunk ||
            rv.end() - rv.offset != ci.chunk_length)
            return fail(err, code, ReadError::kDamaged,
                        "the chunk index at " + std::to_string(ci.chunk_start_offset) + " names no chunk of its length");
        ChunkInfo info;
        info.offset = ci.chunk_start_offset;
        info.length = ci.chunk_length;
        if (!mcap::parse_chunk(rv, &info.header, &why)) return fail(err, code, ReadError::kDamaged, why);
        if (!check_chunk(info.header, code, &why)) return fail(err, code, code ? *code : ReadError::kDamaged, why);
        info.records_at = ci.chunk_start_offset + mcap::kRecordHead + info.header.records_offset;
        info.message_indexes = ci.message_index_offsets;
        info.message_index_length = ci.message_index_length;
        prev_end = ci.chunk_start_offset + ci.chunk_length;
        chunks_.push_back(std::move(info));
    }
    crc_ok_.assign(chunks_.size(), false);

    // caliper.segment and caliper.segment_end.
    for (const auto& mi : mis) {
        if (mi.name != "caliper.segment" && mi.name != "caliper.segment_end") continue;
        uint64_t p = mi.offset;
        mcap::Metadata m;
        if (mi.offset >= f.summary_start ||
            mcap::next_record(d, f.summary_start, &p, &rv, &why) != mcap::Step::kRecord || rv.op != mcap::kMetadata ||
            rv.end() - rv.offset != mi.length || !mcap::parse_metadata(rv, &m, &why) || m.name != mi.name)
            return fail(err, code, ReadError::kDamaged, "the metadata index of " + mi.name + " names no such record");
        if (mi.name == "caliper.segment") {
            segment_meta_ = std::move(m);
        } else {
            has_segment_end_ = true;
            next_segment_ = meta_value(m, "next");
        }
    }
    if (segment_meta_.name.empty())
        return fail(err, code, ReadError::kForeign, "no caliper.segment metadata");

    // The final index, used only when it describes this file.
    const mcap::AttachmentIndex* fin = nullptr;
    for (const auto& ai : ais)
        if (ai.name == kIndexFinalName && ai.media_type == kIndexMediaType) fin = &ai;
    bool have_index = false;
    if (fin && fin->offset < f.summary_start) {
        uint64_t p = fin->offset;
        mcap::Attachment a;
        SegmentIndex idx;
        if (mcap::next_record(d, f.summary_start, &p, &rv, &why) == mcap::Step::kRecord && rv.op == mcap::kAttachment &&
            rv.end() - rv.offset == fin->length && mcap::parse_attachment(rv, &a, &why) &&
            (a.crc == 0 || a.crc == a.computed_crc)) {
            IndexLimits lim;
            lim.memory_budget = opt_.limits.index_budget;
            if (decode_index(rv.body + a.data_offset, (size_t)a.data_size, lim, &idx, &why) && idx.final) {
                bool same = idx.first_chunk == 0 && idx.chunk_offsets.size() == chunks_.size();
                for (size_t i = 0; same && i < chunks_.size(); ++i) same = idx.chunk_offsets[i] == chunks_[i].offset;
                if (same) {
                    scan_ = ScanState();
                    index_ = SegmentIndex();
                    if (accept_index(idx, f.summary_start, &why)) have_index = true;
                }
            }
        }
    }
    if (!have_index) {
        if (!opt_.allow_scan_rebuild) return fail(err, code, ReadError::kDamaged, "its index does not describe it");
        if (!rebuild_from_chunks(err, code)) return false;
        rebuilt_ = true;
    }
    complete_ = true;
    visible_end_ = map_->size();
    return true;
}

bool SegmentReader::accept_index(const SegmentIndex& idx, uint64_t end, std::string* why) {
    auto bad = [&](const std::string& w) {
        if (why) *why = w;
        return false;
    };
    const std::string uid = meta_value(segment_meta_, "uid");
    if (!uid.empty() && idx.uid != uid) return bad("an index of another recording");
    // The channels it defines agree with those known.
    std::map<uint16_t, ChannelDef> added;
    for (const auto& c : idx.channels) {
        auto it = channel_map_.find(c.id);
        if (it != channel_map_.end() && !(it->second == c)) return bad("an index redefines channel " + std::to_string(c.id));
        if (c.role == "scene_part" && c.scene_channel == 0) return bad("a scene part without its scene");
        added[c.id] = c;
    }
    auto known_channel = [&](uint16_t id) { return channel_map_.count(id) || added.count(id); };
    std::map<uint32_t, EntityDef> defs;
    for (const auto& e : index_.entities) defs[e.id] = e;
    for (const auto& e : idx.entities) {
        auto it = defs.find(e.id);
        if (it != defs.end() && !(it->second == e)) return bad("two definitions of entity " + std::to_string(e.id));
        defs[e.id] = e;
    }
    std::set<uint32_t> ents;
    for (const auto& p : defs) ents.insert(p.first);
    uint64_t last_item = index_.entries.empty() ? 0 : index_.entries.back().item;
    for (const auto& e : idx.entries) {
        if (!known_channel(e.channel)) return bad("entry " + std::to_string(e.item) + " names an unknown channel");
        if (e.entity >= 0 && !ents.count((uint32_t)e.entity))
            return bad("entry " + std::to_string(e.item) + " names an unknown entity");
        if (!index_.entries.empty() && !idx.final && e.item <= last_item) return bad("entries out of arrival order");
        if (e.len == 0) return bad("an entry of no bytes");
    }
    for (const auto& x : idx.transforms)
        if (!ents.count(x.entity)) return bad("an entity transform of an unknown entity");
    for (const auto& k : idx.keyframes) {
        if (!known_channel(k.scene_channel)) return bad("a keyframe of an unknown scene");
        for (const auto& key : k.keys) {
            if (key.kind == KeyKind::kTransforms && !ents.count(key.id)) return bad("a keyframe names an unknown entity");
            if (key.kind != KeyKind::kTransforms && !known_channel((uint16_t)key.id))
                return bad("a keyframe names an unknown channel");
        }
    }
    if (idx.timelines.size() > kMaxTimelines) return bad("more than 8 timelines");

    // Accepted.
    for (const auto& c : added) {
        if (!channel_map_.count(c.first)) {
            channel_map_[c.first] = c.second;
            channels_.push_back(c.second);
        }
    }
    if (idx.final) {
        index_ = idx;
        index_.channels = channels_;
    } else {
        if (index_.entries.empty() && index_.chunk_offsets.empty()) index_.first_entry = idx.first_entry;
        index_.final = false;
        index_.segment = idx.segment;
        index_.uid = idx.uid;
        if (idx.timelines.size() >= index_.timelines.size()) index_.timelines = idx.timelines;
        index_.chunk_offsets.insert(index_.chunk_offsets.end(), idx.chunk_offsets.begin(), idx.chunk_offsets.end());
        index_.entries.insert(index_.entries.end(), idx.entries.begin(), idx.entries.end());
        for (const auto& e : idx.entities) {
            bool have = false;
            for (const auto& k : index_.entities)
                if (k.id == e.id) have = true;
            if (!have) index_.entities.push_back(e);
        }
        index_.transforms.insert(index_.transforms.end(), idx.transforms.begin(), idx.transforms.end());
        index_.keyframes.insert(index_.keyframes.end(), idx.keyframes.begin(), idx.keyframes.end());
        index_.channels = channels_;
    }
    visible_end_ = end;
    return true;
}

bool SegmentReader::scan_more(std::string* err, ReadError* code) {
    const uint8_t* d = map_->data();
    const uint64_t n = map_->size();
    ScanState& s = scan_;
    if (s.stopped || s.data_end_seen) return true;
    std::string why;
    mcap::RecordView rv;
    while (true) {
        const uint64_t at = s.pos;
        const mcap::Step st = mcap::next_record(d, n, &s.pos, &rv, &why);
        if (st == mcap::Step::kEnd) break;
        if (st == mcap::Step::kTruncated) {
            // A record still being written, or a torn tail: wait for more, or
            // stop at the commit point. A declared length past every limit is damage.
            if (n - at >= mcap::kRecordHead) {
                uint64_t len = 0;
                std::memcpy(&len, d + at + 1, 8);
                if (len > record_limit(opt_.limits)) {
                    s.stopped = true;
                    s.stop_reason = "a record at offset " + std::to_string(at) + " declares " + std::to_string(len) +
                                    " bytes";
                }
            }
            break;
        }
        bool ok = true;
        bool stop = false;
        switch (rv.op) {
            case mcap::kHeader:
                if (at != mcap::kMagicSize) {
                    stop = true;
                    why = "a second Header record";
                } else {
                    s.header_seen = true;
                }
                break;
            case mcap::kSchema: {
                mcap::Schema sc;
                ok = mcap::parse_schema(rv, &sc, &why);
                if (ok) {
                    schemas_[sc.id] = sc;
                    s.schemas.emplace_back(rv.offset, sc);
                }
                break;
            }
            case mcap::kChannel: {
                mcap::Channel c;
                ok = mcap::parse_channel(rv, &c, &why);
                if (ok) {
                    ok = add_channel(c, &why);
                    if (!ok) {
                        if (code) *code = ReadError::kForeign;
                        return fail(err, code, ReadError::kForeign, why);
                    }
                    s.channels.emplace_back(rv.offset, c);
                }
                break;
            }
            case mcap::kMetadata: {
                mcap::Metadata m;
                ok = mcap::parse_metadata(rv, &m, &why);
                if (!ok) break;
                s.metadata.push_back(mcap::MetadataIndex{rv.offset, rv.end() - rv.offset, m.name});
                if (m.name == "caliper.segment" && segment_meta_.name.empty()) {
                    segment_meta_ = std::move(m);
                    s.base_point = rv.end();
                    s.commit_end = rv.end();
                    s.committed_metadata = s.metadata.size();
                    visible_end_ = rv.end();
                    index_.first_entry = std::strtoull(meta_value(segment_meta_, "first_item").c_str(), nullptr, 10);
                    index_.uid = meta_value(segment_meta_, "uid");
                    CommitMark mark;
                    mark.end = rv.end();
                    mark.metadata = s.metadata.size();
                    s.commits.push_back(mark);
                } else if (m.name == "caliper.segment_end") {
                    has_segment_end_ = true;
                    next_segment_ = meta_value(m, "next");
                }
                break;
            }
            case mcap::kChunk: {
                ChunkInfo info;
                info.offset = rv.offset;
                info.length = rv.end() - rv.offset;
                ok = mcap::parse_chunk(rv, &info.header, &why);
                if (!ok) break;
                ReadError c = ReadError::kNone;
                if (!check_chunk(info.header, &c, &why)) {
                    if (c == ReadError::kUnsupported) return fail(err, code, c, why);
                    ok = false;
                    break;
                }
                info.records_at = rv.offset + mcap::kRecordHead + info.header.records_offset;
                s.chunks.push_back(std::move(info));
                break;
            }
            case mcap::kMessageIndex: {
                mcap::MessageIndex mi;
                ok = mcap::parse_message_index(rv, &mi, &why);
                if (ok && !s.chunks.empty() && s.chunks.size() > s.committed_chunks) {
                    s.chunks.back().message_indexes.emplace_back(mi.channel_id, rv.offset);
                    s.chunks.back().message_index_length += rv.end() - rv.offset;
                }
                break;
            }
            case mcap::kAttachment: {
                mcap::Attachment a;
                ok = mcap::parse_attachment(rv, &a, &why);
                if (!ok) break;
                if (a.media_type != kIndexMediaType || (a.name != kIndexDeltaName && a.name != kIndexFinalName)) break;
                if (a.crc != 0 && a.crc != a.computed_crc) {
                    stop = true;
                    why = "an index attachment whose CRC does not match";
                    break;
                }
                SegmentIndex idx;
                IndexLimits lim;
                lim.memory_budget = opt_.limits.index_budget;
                if (!decode_index(rv.body + a.data_offset, (size_t)a.data_size, lim, &idx, &why)) {
                    stop = true;
                    break;
                }
                // The index names exactly the chunks found since the previous commit point.
                const size_t from = idx.final ? 0 : s.committed_chunks;
                bool same = idx.first_chunk == from && idx.chunk_offsets.size() == s.chunks.size() - from &&
                            idx.final == (a.name == kIndexFinalName) && s.base_point != 0;
                for (size_t i = 0; same && i < idx.chunk_offsets.size(); ++i)
                    same = idx.chunk_offsets[i] == s.chunks[from + i].offset;
                if (!same) {
                    stop = true;
                    why = "an index attachment at offset " + std::to_string(rv.offset) +
                          " does not name the chunks before it";
                    break;
                }
                if (idx.final) index_ = SegmentIndex();
                if (!accept_index(idx, rv.end(), &why)) {
                    stop = true;
                    break;
                }
                s.attachments.push_back(mcap::AttachmentIndex{rv.offset, rv.end() - rv.offset, a.log_time,
                                                              a.create_time, a.data_size, a.name, a.media_type});
                s.committed_chunks = s.chunks.size();
                s.commit_end = rv.end();
                s.committed_attachments = s.attachments.size();
                s.committed_metadata = s.metadata.size();
                chunks_.assign(s.chunks.begin(), s.chunks.end());
                crc_ok_.resize(chunks_.size(), false);
                {
                    CommitMark mark;
                    mark.end = rv.end();
                    mark.chunks = s.chunks.size();
                    mark.entries = index_.entries.size();
                    mark.transforms = index_.transforms.size();
                    mark.keyframes = index_.keyframes.size();
                    mark.entities = index_.entities.size();
                    mark.attachments = s.attachments.size();
                    mark.metadata = s.metadata.size();
                    s.commits.push_back(mark);
                }
                break;
            }
            case mcap::kPadding:
                if (!mcap::padding_is_zeros(rv)) {
                    stop = true;
                    why = "a padding record that is not zeros";
                }
                break;
            case mcap::kDataEnd:
                s.data_end_seen = true;
                break;
            default: break;   // unknown and summary records are skipped by their length
        }
        if (!ok) {
            stop = true;
            why = std::string("the ") + mcap::op_name(rv.op) + " record at offset " + std::to_string(rv.offset) + ": " + why;
        }
        if (stop) {
            s.stopped = true;
            s.stop_reason = why;
            s.pos = at;
            break;
        }
        if (s.data_end_seen) break;
    }
    return true;
}

bool SegmentReader::refresh(std::string* err, ReadError* code) {
    if (complete_) return true;
    std::string why;
    File f;
    if (!File::open_ro(path_, &f, &why)) return fail(err, code, ReadError::kIo, why);
    uint64_t size = 0;
    if (!f.size(&size, &why)) return fail(err, code, ReadError::kIo, why);
    if (size < map_->size()) return fail(err, code, ReadError::kDamaged, "the file shrank while it was read");
    if (size == map_->size()) return true;
    std::shared_ptr<Mapping> m = Mapping::map_fd(f.fd(), size, &why);
    if (!m) return fail(err, code, ReadError::kIo, why);
    map_ = std::move(m);
    // A writer that finished: read it as a finished file.
    bool usable = false;
    if (size >= 2 * mcap::kMagicSize &&
        std::memcmp(map_->data() + size - mcap::kMagicSize, mcap::kMagic, mcap::kMagicSize) == 0) {
        SegmentReader fresh;
        fresh.path_ = path_;
        fresh.opt_ = opt_;
        fresh.map_ = map_;
        fresh.header_ = header_;
        ReadError c = ReadError::kNone;
        const bool ok = fresh.read_complete(&why, &c, &usable);
        if (usable) {
            if (!ok) return fail(err, code, c, why);
            schemas_ = std::move(fresh.schemas_);
            channel_map_ = std::move(fresh.channel_map_);
            channels_ = std::move(fresh.channels_);
            chunks_ = std::move(fresh.chunks_);
            index_ = std::move(fresh.index_);
            segment_meta_ = std::move(fresh.segment_meta_);
            has_segment_end_ = fresh.has_segment_end_;
            next_segment_ = fresh.next_segment_;
            rebuilt_ = fresh.rebuilt_;
            complete_ = true;
            visible_end_ = size;
            crc_ok_.assign(chunks_.size(), false);
            cache_.clear();
            cache_bytes_ = 0;
            return true;
        }
    }
    return scan_more(err, code);
}

bool SegmentReader::chunk_records(size_t chunk, FrameRef* out, std::string* err) const {
    if (chunk >= chunks_.size()) {
        if (err) *err = "chunk " + std::to_string(chunk) + " is not in the segment";
        return false;
    }
    const ChunkInfo& c = chunks_[chunk];
    if (c.records_at + c.header.records_size > map_->size()) {
        if (err) *err = "a chunk runs past the end of the file";
        return false;
    }
    const uint8_t* src = map_->data() + c.records_at;
    if (c.header.compression.empty()) {
        if (!crc_ok_[chunk]) {
            if (c.header.uncompressed_crc && crc32(src, (size_t)c.header.records_size) != c.header.uncompressed_crc) {
                if (err) *err = "the CRC of the chunk at offset " + std::to_string(c.offset) + " does not match";
                return false;
            }
            crc_ok_[chunk] = true;
        }
        out->data = src;
        out->size = (size_t)c.header.records_size;
        out->keep = map_;
        return true;
    }
    auto it = cache_.find(chunk);
    if (it == cache_.end()) {
        auto buf = std::make_shared<std::vector<uint8_t>>((size_t)c.header.uncompressed_size);
        std::string why;
        if (!zstd_decompress_exact(src, (size_t)c.header.records_size, buf->data(), buf->size(), &why)) {
            if (err) *err = "the chunk at offset " + std::to_string(c.offset) + ": " + why;
            return false;
        }
        if (c.header.uncompressed_crc && crc32(buf->data(), buf->size()) != c.header.uncompressed_crc) {
            if (err) *err = "the CRC of the chunk at offset " + std::to_string(c.offset) + " does not match";
            return false;
        }
        // Make room, oldest first.
        while (cache_bytes_ + buf->size() > opt_.limits.chunk_cache && !cache_.empty()) {
            auto oldest = cache_.begin();
            for (auto j = cache_.begin(); j != cache_.end(); ++j)
                if (j->second.used < oldest->second.used) oldest = j;
            cache_bytes_ -= oldest->second.data->size();
            cache_.erase(oldest);
        }
        cache_bytes_ += buf->size();
        it = cache_.emplace(chunk, CacheEntry{std::move(buf), 0}).first;
    }
    it->second.used = ++cache_clock_;
    out->data = it->second.data->data();
    out->size = it->second.data->size();
    out->keep = it->second.data;
    return true;
}

bool SegmentReader::frame(const Entry& e, FrameRef* out, std::string* err) const {
    FrameRef rec;
    if (!chunk_records(e.chunk, &rec, err)) return false;
    const uint64_t head = mcap::kRecordHead + mcap::kMessageFields;
    if (e.offset < head || (uint64_t)e.offset + e.len > rec.size) {
        if (err) *err = "item " + std::to_string(e.item) + " lies outside its chunk";
        return false;
    }
    const uint8_t* m = rec.data + e.offset - head;
    uint64_t len = 0;
    uint16_t channel = 0;
    uint32_t sequence = 0;
    std::memcpy(&len, m + 1, 8);
    std::memcpy(&channel, m + 9, 2);
    std::memcpy(&sequence, m + 11, 4);
    if (m[0] != mcap::kMessage || len != mcap::kMessageFields + e.len || channel != e.channel || sequence != e.ordinal) {
        if (err) *err = "item " + std::to_string(e.item) + " does not match the message record at its place";
        return false;
    }
    if (opt_.limits.check_frames) {
        caliper_net::wire::Frame f;
        caliper_net::wire::FrameError fe;
        if (!caliper_net::wire::decode_frame(rec.data + e.offset, e.len, &f, &fe)) {
            if (err) *err = "item " + std::to_string(e.item) + ": " + fe.reason + ": " + fe.message;
            return false;
        }
    }
    out->data = rec.data + e.offset;
    out->size = e.len;
    out->keep = rec.keep;
    return true;
}

bool SegmentReader::rebuild_from_chunks(std::string* err, ReadError* code) {
    IndexBuilder builder;
    SegmentIndex idx;
    idx.final = true;
    idx.uid = meta_value(segment_meta_, "uid");
    idx.segment = (uint32_t)std::strtoul(meta_value(segment_meta_, "segment").c_str(), nullptr, 10);
    idx.first_entry = std::strtoull(meta_value(segment_meta_, "first_item").c_str(), nullptr, 10);
    idx.timelines = {TimelineDecl{"step", "sequence", false}, TimelineDecl{"time", "time", true}};
    {
        Json tl;
        std::string why;
        const std::string text = meta_value(segment_meta_, "timelines");
        if (Json::parse(text.data(), text.size(), &tl, &why) && tl.is_array() && tl.size() <= kMaxTimelines &&
            tl.size() >= 2) {
            idx.timelines.clear();
            for (const Json& t : tl.items()) {
                TimelineDecl dcl;
                const Json* nm = t.find("name");
                const Json* kd = t.find("kind");
                const Json* ep = t.find("epoch");
                if (nm && nm->is_string()) dcl.name = nm->as_string();
                if (kd && kd->is_string()) dcl.kind = kd->as_string();
                if (ep && ep->is_bool()) dcl.epoch = ep->as_bool();
                idx.timelines.push_back(dcl);
            }
        }
    }
    for (const auto& c : channels_) builder.add_channel(c, nullptr);
    uint64_t item = idx.first_entry;
    for (size_t ci = 0; ci < chunks_.size(); ++ci) {
        idx.chunk_offsets.push_back(chunks_[ci].offset);
        FrameRef rec;
        std::string why;
        if (!chunk_records(ci, &rec, &why)) return fail(err, code, ReadError::kDamaged, why);
        uint64_t p = 0;
        mcap::RecordView rv;
        for (;;) {
            const mcap::Step st = mcap::next_record(rec.data, rec.size, &p, &rv, &why);
            if (st == mcap::Step::kEnd) break;
            if (st == mcap::Step::kTruncated) return fail(err, code, ReadError::kDamaged, "inside a chunk: " + why);
            if (rv.op == mcap::kSchema) {
                mcap::Schema sc;
                if (!mcap::parse_schema(rv, &sc, &why)) return fail(err, code, ReadError::kDamaged, why);
                schemas_[sc.id] = sc;
            } else if (rv.op == mcap::kChannel) {
                mcap::Channel c;
                if (!mcap::parse_channel(rv, &c, &why) || !add_channel(c, &why))
                    return fail(err, code, ReadError::kForeign, why);
                builder.add_channel(channel_map_[c.id], nullptr);
            } else if (rv.op == mcap::kMessage) {
                mcap::MessageHeader mh;
                if (!mcap::parse_message(rv, &mh, &why)) return fail(err, code, ReadError::kDamaged, why);
                auto ch = channel_map_.find(mh.channel_id);
                if (ch == channel_map_.end())
                    return fail(err, code, ReadError::kDamaged, "a message on an unknown channel");
                const uint8_t* data = rv.body + mcap::kMessageFields;
                const size_t len = (size_t)(rv.length - mcap::kMessageFields);
                FrameInfo info;
                if (!describe_frame(data, len, &info, &why))
                    return fail(err, code, ReadError::kDamaged, "item " + std::to_string(item) + ": " + why);
                if (info.item == ItemKind::kViews && info.has_timelines && info.timelines.size() > idx.timelines.size())
                    idx.timelines = info.timelines;
                Entry e;
                e.item = item++;
                e.chunk = (uint32_t)ci;
                e.offset = (uint32_t)(rv.offset + mcap::kRecordHead + mcap::kMessageFields);
                e.len = (uint32_t)len;
                e.channel = mh.channel_id;
                e.type = info.type;
                e.flags = info.flags;
                e.ordinal = mh.sequence;
                if (!(info.flags & kFlagStatic)) {
                    if (info.stamp.empty()) {
                        e.flags |= kFlagUnstamped;
                        e.stamp[1] = (int64_t)mh.log_time;
                    } else {
                        for (size_t t = 0; t < info.stamp.size() && t < idx.timelines.size(); ++t) e.stamp[t] = info.stamp[t];
                    }
                }
                IndexBuilder::Added added;
                builder.add(e, ch->second, info, idx.timelines.size(), (int64_t)mh.log_time, &added);
                idx.transforms.insert(idx.transforms.end(), added.transforms.begin(), added.transforms.end());
                if (added.has_keyframe) idx.keyframes.push_back(added.keyframe);
                idx.entries.push_back(e);
            }
        }
    }
    idx.entities = builder.entities();
    idx.channels = channels_;
    index_ = std::move(idx);
    return true;
}

}  // namespace caliper_rec
