#include "recording/segment_writer.h"

#include "recording/index.h"
#include "recording/zstd_codec.h"

#include <cstring>

namespace caliper_rec {

namespace {

bool fail(std::string* err, const std::string& why) {
    if (err) *err = why;
    return false;
}

}  // namespace

bool SegmentWriter::write(const void* p, size_t n, std::string* err) {
    if (!file_.append(p, n, err)) return false;
    data_crc_.update(p, n);
    offset_ += n;
    return true;
}

bool SegmentWriter::write_large(const std::vector<uint8_t>& head, const uint8_t* frame, size_t n,
                                uint32_t frame_crc, std::string* err) {
    if (!file_.append2(head.data(), head.size(), frame, n, err)) return false;
    data_crc_.update(head.data(), head.size());
    data_crc_.append_crc(frame_crc, n);
    offset_ += head.size() + n;
    return true;
}

bool SegmentWriter::open(const SegmentOptions& options, bool* locked, std::string* err) {
    if (locked) *locked = false;
    opt_ = options;
    if (!File::create_new(opt_.path, &file_, err)) return false;
    if (opt_.lock) {
        bool busy = false;
        if (!file_.try_lock(&busy, err)) {
            if (locked) *locked = busy;
            file_.close();
            return false;
        }
    }
    for (const auto& s : opt_.schemas) schemas_[s.id] = s;
    for (const auto& c : opt_.channels) channels_[c.id] = c;

    std::vector<uint8_t> head;
    mcap::put_magic(head);
    mcap::put_header(head, mcap::Header{kProfile, opt_.library});
    // The preamble: every schema and channel known so far, so that the
    // segment's summary lists only what its data section holds.
    std::vector<uint16_t> sw, cw;
    for (const auto& s : schemas_) {
        mcap::put_schema(head, s.second);
        sw.push_back(s.first);
    }
    for (const auto& c : channels_) {
        mcap::put_channel(head, c.second);
        cw.push_back(c.first);
    }
    const uint64_t meta_at = head.size();
    const size_t meta_len = mcap::put_metadata(head, opt_.segment_meta);
    if (!write(head.data(), head.size(), err)) {
        file_.close();
        return false;
    }
    mark_written(sw, cw);
    metadata_indexes_.push_back(mcap::MetadataIndex{meta_at, meta_len, opt_.segment_meta.name});
    return true;
}

void SegmentWriter::add_schema(const mcap::Schema& s) { schemas_.emplace(s.id, s); }

void SegmentWriter::add_channel(const mcap::Channel& c) { channels_.emplace(c.id, c); }

void SegmentWriter::prefix_for(uint16_t channel, std::vector<uint8_t>* out, std::vector<uint16_t>* sw,
                               std::vector<uint16_t>* cw) {
    if (channels_written_.count(channel)) return;
    auto c = channels_.find(channel);
    if (c == channels_.end()) return;
    const uint16_t sid = c->second.schema_id;
    if (sid && !schemas_written_.count(sid)) {
        auto s = schemas_.find(sid);
        if (s != schemas_.end()) {
            mcap::put_schema(*out, s->second);
            sw->push_back(sid);
        }
    }
    mcap::put_channel(*out, c->second);
    cw->push_back(channel);
}

void SegmentWriter::mark_written(const std::vector<uint16_t>& sw, const std::vector<uint16_t>& cw) {
    schemas_written_.insert(sw.begin(), sw.end());
    channels_written_.insert(cw.begin(), cw.end());
}

void SegmentWriter::note_message(uint16_t channel, uint64_t log_time) {
    ++message_count_;
    ++channel_counts_[channel];
    if (!any_message_) {
        min_time_ = max_time_ = log_time;
        any_message_ = true;
    } else {
        if (log_time < min_time_) min_time_ = log_time;
        if (log_time > max_time_) max_time_ = log_time;
    }
}

bool SegmentWriter::add_message(const mcap::MessageHeader& h, const uint8_t* frame, size_t n, uint64_t section,
                                Placement* at, std::string* err) {
    if (!channels_.count(h.channel_id)) return fail(err, "message on unknown channel " + std::to_string(h.channel_id));
    std::vector<uint8_t> prefix;
    std::vector<uint16_t> sw, cw;
    prefix_for(h.channel_id, &prefix, &sw, &cw);

    if (n >= opt_.large_frame) {
        if (!close_chunk(err)) return false;
        std::vector<uint8_t> msg_head;
        mcap::put_message_head(msg_head, h, n);
        const uint64_t records_size = prefix.size() + msg_head.size() + n;
        const uint64_t chunk_head = mcap::chunk_head_size(0);
        // Where the largest section would start without padding.
        const uint64_t pos = offset_ + chunk_head + prefix.size() + msg_head.size() + section;
        uint64_t need = (opt_.align - pos % opt_.align) % opt_.align;
        if (need != 0 && need < mcap::kRecordHead) need += opt_.align;
        if (need) {
            std::vector<uint8_t> pad;
            mcap::put_padding(pad, need);
            if (!write(pad.data(), pad.size(), err)) return false;
        }
        const uint32_t frame_crc = crc32(frame, n);
        Crc32 rc;
        rc.update(prefix.data(), prefix.size());
        rc.update(msg_head.data(), msg_head.size());
        rc.append_crc(frame_crc, n);
        mcap::ChunkHeader ch;
        ch.message_start_time = ch.message_end_time = h.log_time;
        ch.uncompressed_size = records_size;
        ch.uncompressed_crc = rc.value();
        ch.compression = "";
        ch.records_size = records_size;
        std::vector<uint8_t> head;
        mcap::put_chunk_head(head, ch);
        head.insert(head.end(), prefix.begin(), prefix.end());
        head.insert(head.end(), msg_head.begin(), msg_head.end());
        const uint64_t chunk_offset = offset_;
        if (!write_large(head, frame, n, frame_crc, err)) return false;
        mark_written(sw, cw);
        // Its message index.
        std::vector<uint8_t> mi;
        const uint64_t mi_offset = offset_;
        mcap::put_message_index(mi, mcap::MessageIndex{h.channel_id, {{h.log_time, (uint64_t)prefix.size()}}});
        if (!write(mi.data(), mi.size(), err)) return false;
        mcap::ChunkIndex ci;
        ci.message_start_time = ci.message_end_time = h.log_time;
        ci.chunk_start_offset = chunk_offset;
        ci.chunk_length = head.size() + n;
        ci.message_index_offsets = {{h.channel_id, mi_offset}};
        ci.message_index_length = mi.size();
        ci.compression = "";
        ci.compressed_size = records_size;
        ci.uncompressed_size = records_size;
        if (at) {
            at->chunk = (uint32_t)chunk_indexes_.size();
            at->offset = (uint32_t)(prefix.size() + msg_head.size());
            at->file_offset = chunk_offset + chunk_head + prefix.size() + msg_head.size();
        }
        chunk_indexes_.push_back(std::move(ci));
        note_message(h.channel_id, h.log_time);
        return true;
    }

    const uint64_t rec_size = prefix.size() + mcap::kRecordHead + mcap::kMessageFields + n;
    if (chunk_has_message_ && chunk_.size() + rec_size > opt_.chunk_bytes) {
        if (!close_chunk(err)) return false;
        // The prefix was computed for this chunk; nothing was marked written yet.
    }
    chunk_.insert(chunk_.end(), prefix.begin(), prefix.end());
    mark_written(sw, cw);
    const uint64_t rec_offset = chunk_.size();
    mcap::put_message_head(chunk_, h, n);
    chunk_.insert(chunk_.end(), frame, frame + n);
    chunk_msg_index_[h.channel_id].emplace_back(h.log_time, rec_offset);
    if (!chunk_has_message_) {
        chunk_start_ = chunk_end_ = h.log_time;
        chunk_has_message_ = true;
    } else {
        if (h.log_time < chunk_start_) chunk_start_ = h.log_time;
        if (h.log_time > chunk_end_) chunk_end_ = h.log_time;
    }
    if (at) {
        at->chunk = (uint32_t)chunk_indexes_.size();
        at->offset = (uint32_t)(rec_offset + mcap::kRecordHead + mcap::kMessageFields);
        at->file_offset = 0;
    }
    note_message(h.channel_id, h.log_time);
    return true;
}

bool SegmentWriter::close_chunk(std::string* err) {
    if (!chunk_has_message_) return true;
    std::vector<uint8_t> z;
    if (!zstd_compress(chunk_.data(), chunk_.size(), opt_.zstd_level, &z, err)) return false;
    mcap::ChunkHeader ch;
    ch.message_start_time = chunk_start_;
    ch.message_end_time = chunk_end_;
    ch.uncompressed_size = chunk_.size();
    ch.uncompressed_crc = crc32(chunk_.data(), chunk_.size());
    ch.compression = "zstd";
    ch.records_size = z.size();
    std::vector<uint8_t> head;
    mcap::put_chunk_head(head, ch);
    const uint64_t chunk_offset = offset_;
    if (!file_.append2(head.data(), head.size(), z.data(), z.size(), err)) return false;
    data_crc_.update(head.data(), head.size());
    data_crc_.update(z.data(), z.size());
    offset_ += head.size() + z.size();

    std::vector<uint8_t> mis;
    mcap::ChunkIndex ci;
    for (auto& p : chunk_msg_index_) {
        ci.message_index_offsets.emplace_back(p.first, offset_ + mis.size());
        mcap::put_message_index(mis, mcap::MessageIndex{p.first, std::move(p.second)});
    }
    if (!write(mis.data(), mis.size(), err)) return false;
    ci.message_start_time = chunk_start_;
    ci.message_end_time = chunk_end_;
    ci.chunk_start_offset = chunk_offset;
    ci.chunk_length = head.size() + z.size();
    ci.message_index_length = mis.size();
    ci.compression = "zstd";
    ci.compressed_size = z.size();
    ci.uncompressed_size = chunk_.size();
    chunk_indexes_.push_back(std::move(ci));
    chunk_.clear();
    chunk_msg_index_.clear();
    chunk_has_message_ = false;
    return true;
}

bool SegmentWriter::add_attachment(const std::string& name, const std::string& media_type, uint64_t log_time,
                                   const std::vector<uint8_t>& data, std::string* err) {
    mcap::Attachment a;
    a.log_time = log_time;
    a.create_time = log_time;
    a.name = name;
    a.media_type = media_type;
    std::vector<uint8_t> rec;
    mcap::put_attachment(rec, a, data.data(), data.size());
    const uint64_t at = offset_;
    if (!write(rec.data(), rec.size(), err)) return false;
    mcap::AttachmentIndex ai;
    ai.offset = at;
    ai.length = rec.size();
    ai.log_time = log_time;
    ai.create_time = log_time;
    ai.data_size = data.size();
    ai.name = name;
    ai.media_type = media_type;
    attachment_indexes_.push_back(std::move(ai));
    return true;
}

bool SegmentWriter::add_metadata(const mcap::Metadata& m, std::string* err) {
    std::vector<uint8_t> rec;
    mcap::put_metadata(rec, m);
    const uint64_t at = offset_;
    if (!write(rec.data(), rec.size(), err)) return false;
    metadata_indexes_.push_back(mcap::MetadataIndex{at, rec.size(), m.name});
    return true;
}

bool SegmentWriter::sync(std::string* err) { return file_.sync(opt_.full_sync, opt_.syncs, err); }

std::vector<uint8_t> summary_tail(const SummaryParts& p) {
    std::vector<uint8_t> tail;
    mcap::put_data_end(tail, p.data_crc);
    const uint64_t summary_start = p.data_end_offset + tail.size();
    // The summary, grouped by opcode.
    std::vector<uint8_t> sum;
    std::vector<mcap::SummaryOffset> groups;
    auto group = [&](uint8_t op, size_t from) {
        if (sum.size() > from) groups.push_back(mcap::SummaryOffset{op, summary_start + from, sum.size() - from});
    };
    size_t from = sum.size();
    for (const auto& s : p.schemas) mcap::put_schema(sum, s);
    group(mcap::kSchema, from);
    from = sum.size();
    for (const auto& c : p.channels) mcap::put_channel(sum, c);
    group(mcap::kChannel, from);
    from = sum.size();
    mcap::put_statistics(sum, p.statistics);
    group(mcap::kStatistics, from);
    from = sum.size();
    for (const auto& ci : p.chunk_indexes) mcap::put_chunk_index(sum, ci);
    group(mcap::kChunkIndex, from);
    from = sum.size();
    for (const auto& ai : p.attachment_indexes) mcap::put_attachment_index(sum, ai);
    group(mcap::kAttachmentIndex, from);
    from = sum.size();
    for (const auto& mi : p.metadata_indexes) mcap::put_metadata_index(sum, mi);
    group(mcap::kMetadataIndex, from);

    const uint64_t offsets_start = summary_start + sum.size();
    for (const auto& g : groups) mcap::put_summary_offset(sum, g);
    mcap::Footer f;
    f.summary_start = summary_start;
    f.summary_offset_start = groups.empty() ? 0 : offsets_start;
    // The summary CRC covers the summary, the summary offsets and the footer up
    // to and including summary_offset_start.
    std::vector<uint8_t> foot;
    mcap::put_footer(foot, f);
    Crc32 sc;
    sc.update(sum.data(), sum.size());
    sc.update(foot.data(), mcap::kRecordHead + 16);
    f.summary_crc = sc.value();
    foot.clear();
    mcap::put_footer(foot, f);
    tail.insert(tail.end(), sum.begin(), sum.end());
    tail.insert(tail.end(), foot.begin(), foot.end());
    mcap::put_magic(tail);
    return tail;
}

bool SegmentWriter::finish(const std::vector<uint8_t>* final_index, const mcap::Metadata* segment_end,
                           uint64_t log_time, bool do_sync, std::string* err) {
    if (!close_chunk(err)) return false;
    if (final_index && !add_attachment(kIndexFinalName, kIndexMediaType, log_time, *final_index, err)) return false;
    if (segment_end && !add_metadata(*segment_end, err)) return false;
    SummaryParts p;
    p.data_end_offset = offset_;
    p.data_crc = data_crc_.value();
    for (uint16_t id : schemas_written_) p.schemas.push_back(schemas_[id]);
    for (uint16_t id : channels_written_) p.channels.push_back(channels_[id]);
    mcap::Statistics& st = p.statistics;
    st.message_count = message_count_;
    st.schema_count = (uint16_t)schemas_written_.size();
    st.channel_count = (uint32_t)channels_written_.size();
    st.attachment_count = (uint32_t)attachment_indexes_.size();
    st.metadata_count = (uint32_t)metadata_indexes_.size();
    st.chunk_count = (uint32_t)chunk_indexes_.size();
    st.message_start_time = any_message_ ? min_time_ : 0;
    st.message_end_time = any_message_ ? max_time_ : 0;
    for (const auto& c : channel_counts_) st.channel_message_counts.emplace_back(c.first, c.second);
    p.chunk_indexes = chunk_indexes_;
    p.attachment_indexes = attachment_indexes_;
    p.metadata_indexes = metadata_indexes_;
    const std::vector<uint8_t> tail = summary_tail(p);
    if (!file_.append(tail.data(), tail.size(), err)) return false;
    offset_ += tail.size();
    return !do_sync || sync(err);
}

}  // namespace caliper_rec
