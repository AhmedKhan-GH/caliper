#include "recording/recovery.h"

#include "recording/crc32.h"
#include "recording/index.h"
#include "recording/segment_writer.h"

#include <map>

namespace caliper_rec {

namespace {

bool fail(std::string* err, ReadError* code, ReadError c, const std::string& why) {
    if (err) *err = why;
    if (code) *code = c;
    return false;
}

}  // namespace

bool recover_segment(const std::string& path, bool lock_file, bool full_sync, SyncCounter* syncs,
                     RecoveryResult* out, std::string* err, ReadError* code) {
    if (code) *code = ReadError::kNone;
    *out = RecoveryResult();
    std::string why;
    File f;
    if (!File::open_rw(path, &f, &why)) return fail(err, code, ReadError::kIo, "caliper: " + why);
    if (lock_file) {
        bool busy = false;
        if (!f.try_lock(&busy, &why)) {
            if (busy)
                return fail(err, code, ReadError::kLocked, "caliper: recording is locked by another writer: " + path);
            return fail(err, code, ReadError::kIo, "caliper: " + why);
        }
    }
    SegmentReader::Options ro;
    ro.limits.check_frames = false;
    ReadError rc = ReadError::kNone;
    auto reader = SegmentReader::open(path, ro, &why, &rc);
    if (!reader) return fail(err, code, rc, why);
    out->bytes_before = reader->file_size();
    if (reader->complete()) {
        out->was_complete = true;
        out->bytes_after = out->bytes_before;
        out->items = reader->index().entries.size();
        return true;
    }
    const ScanState& sc = reader->scan();
    out->reason = sc.stop_reason;
    if (sc.commits.empty()) return fail(err, code, ReadError::kEmpty, "caliper: " + path + " has no commit point");

    // The newest commit point whose chunks all pass their CRC.
    size_t keep = sc.commits.size() - 1;
    for (size_t c = 0; c < sc.commits.back().chunks; ++c) {
        FrameRef rec;
        if (!reader->chunk_records(c, &rec, &why)) {
            while (keep > 0 && sc.commits[keep].chunks > c) --keep;
            if (out->reason.empty()) out->reason = why;
            break;
        }
    }
    const CommitMark& mark = sc.commits[keep];
    const uint64_t cut = mark.end;

    // What the data section holds up to the cut: schemas and channels at the
    // top level and inside the chunks, and the messages of each channel.
    std::map<uint16_t, mcap::Schema> schemas;
    std::map<uint16_t, mcap::Channel> channels;
    for (const auto& s : sc.schemas)
        if (s.first < cut) schemas[s.second.id] = s.second;
    for (const auto& c : sc.channels)
        if (c.first < cut) channels[c.second.id] = c.second;
    mcap::Statistics st;
    std::map<uint16_t, uint64_t> counts;
    bool any = false;
    std::vector<mcap::ChunkIndex> cis;
    for (size_t c = 0; c < mark.chunks; ++c) {
        const ChunkInfo& info = sc.chunks[c];
        FrameRef rec;
        if (!reader->chunk_records(c, &rec, &why)) return fail(err, code, ReadError::kDamaged, "caliper: " + why);
        uint64_t p = 0;
        mcap::RecordView rv;
        for (;;) {
            const mcap::Step step = mcap::next_record(rec.data, rec.size, &p, &rv, &why);
            if (step == mcap::Step::kEnd) break;
            if (step == mcap::Step::kTruncated)
                return fail(err, code, ReadError::kDamaged, "caliper: inside a chunk: " + why);
            if (rv.op == mcap::kSchema) {
                mcap::Schema s;
                if (!mcap::parse_schema(rv, &s, &why)) return fail(err, code, ReadError::kDamaged, "caliper: " + why);
                schemas[s.id] = s;
            } else if (rv.op == mcap::kChannel) {
                mcap::Channel ch;
                if (!mcap::parse_channel(rv, &ch, &why)) return fail(err, code, ReadError::kDamaged, "caliper: " + why);
                channels[ch.id] = ch;
            } else if (rv.op == mcap::kMessage) {
                mcap::MessageHeader mh;
                if (!mcap::parse_message(rv, &mh, &why)) return fail(err, code, ReadError::kDamaged, "caliper: " + why);
                ++st.message_count;
                ++counts[mh.channel_id];
                if (!any) {
                    st.message_start_time = st.message_end_time = mh.log_time;
                    any = true;
                } else {
                    st.message_start_time = std::min(st.message_start_time, mh.log_time);
                    st.message_end_time = std::max(st.message_end_time, mh.log_time);
                }
            }
        }
        mcap::ChunkIndex ci;
        ci.message_start_time = info.header.message_start_time;
        ci.message_end_time = info.header.message_end_time;
        ci.chunk_start_offset = info.offset;
        ci.chunk_length = info.length;
        ci.message_index_offsets = info.message_indexes;
        ci.message_index_length = info.message_index_length;
        ci.compression = info.header.compression;
        ci.compressed_size = info.header.records_size;
        ci.uncompressed_size = info.header.uncompressed_size;
        cis.push_back(std::move(ci));
    }

    // The final index: the deltas up to the cut.
    const SegmentIndex& merged = reader->index();
    SegmentIndex fin;
    fin.final = true;
    fin.segment = merged.segment;
    fin.uid = merged.uid;
    fin.timelines = merged.timelines;
    fin.first_entry = merged.first_entry;
    fin.first_chunk = 0;
    for (size_t c = 0; c < mark.chunks; ++c) fin.chunk_offsets.push_back(sc.chunks[c].offset);
    for (const auto& c : reader->channels())
        if (channels.count(c.id)) fin.channels.push_back(c);
    fin.entries.assign(merged.entries.begin(), merged.entries.begin() + (long)mark.entries);
    fin.transforms.assign(merged.transforms.begin(), merged.transforms.begin() + (long)mark.transforms);
    fin.keyframes.assign(merged.keyframes.begin(), merged.keyframes.begin() + (long)mark.keyframes);
    fin.entities.assign(merged.entities.begin(), merged.entities.begin() + (long)mark.entities);
    std::vector<uint8_t> data;
    if (!encode_index(fin, &data, &why)) return fail(err, code, ReadError::kIo, "caliper: " + why);

    // The data section's CRC up to the cut, before the file shrinks.
    Crc32 dcrc;
    dcrc.update(reader->mapping()->data(), (size_t)cut);
    mcap::Attachment a;
    a.log_time = a.create_time = any ? st.message_end_time : 0;
    a.name = kIndexFinalName;
    a.media_type = kIndexMediaType;
    std::vector<uint8_t> bytes;
    mcap::put_attachment(bytes, a, data.data(), data.size());
    dcrc.update(bytes.data(), bytes.size());

    SummaryParts parts;
    parts.data_end_offset = cut + bytes.size();
    parts.data_crc = dcrc.value();
    for (const auto& s : schemas) parts.schemas.push_back(s.second);
    for (const auto& c : channels) parts.channels.push_back(c.second);
    parts.attachment_indexes.assign(sc.attachments.begin(), sc.attachments.begin() + (long)mark.attachments);
    parts.attachment_indexes.push_back(mcap::AttachmentIndex{cut, bytes.size(), a.log_time, a.create_time,
                                                             data.size(), a.name, a.media_type});
    parts.metadata_indexes.assign(sc.metadata.begin(), sc.metadata.begin() + (long)mark.metadata);
    parts.chunk_indexes = std::move(cis);
    st.schema_count = (uint16_t)schemas.size();
    st.channel_count = (uint32_t)channels.size();
    st.attachment_count = (uint32_t)parts.attachment_indexes.size();
    st.metadata_count = (uint32_t)parts.metadata_indexes.size();
    st.chunk_count = (uint32_t)parts.chunk_indexes.size();
    for (const auto& c : counts) st.channel_message_counts.emplace_back(c.first, c.second);
    parts.statistics = st;
    const std::vector<uint8_t> tail = summary_tail(parts);
    bytes.insert(bytes.end(), tail.begin(), tail.end());

    reader.reset();   // the mapping goes before the file is cut
    if (!f.truncate(cut, &why) || !f.append(bytes.data(), bytes.size(), &why) || !f.sync(full_sync, syncs, &why))
        return fail(err, code, ReadError::kIo, "caliper: cannot repair " + path + ": " + why);
    out->recovered = true;
    out->cut_at = cut;
    out->bytes_after = cut + bytes.size();
    out->items = fin.entries.size();
    return true;
}

}  // namespace caliper_rec
