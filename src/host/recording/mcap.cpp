#include "recording/mcap.h"

#include "net/json.h"
#include "recording/crc32.h"

#include <cstring>

namespace caliper_rec {
namespace mcap {

namespace {

// ---- little-endian output ----
struct Out {
    std::vector<uint8_t>& v;
    size_t start;
    explicit Out(std::vector<uint8_t>& out) : v(out), start(out.size()) {}
    void u8(uint8_t x) { v.push_back(x); }
    void u16(uint16_t x) { raw(&x, 2); }
    void u32(uint32_t x) { raw(&x, 4); }
    void u64(uint64_t x) { raw(&x, 8); }
    void raw(const void* p, size_t n) {
        const uint8_t* b = static_cast<const uint8_t*>(p);
        v.insert(v.end(), b, b + n);
    }
    void str(const std::string& s) {
        u32((uint32_t)s.size());
        raw(s.data(), s.size());
    }
    void kv(const KeyValues& m) {
        size_t bytes = 0;
        for (const auto& p : m) bytes += 8 + p.first.size() + p.second.size();
        u32((uint32_t)bytes);
        for (const auto& p : m) {
            str(p.first);
            str(p.second);
        }
    }
    // Opcode and a length placeholder; finish() patches the length.
    size_t begin(uint8_t op) {
        u8(op);
        const size_t at = v.size();
        u64(0);
        return at;
    }
    size_t finish(size_t len_at) {
        const uint64_t len = v.size() - (len_at + 8);
        std::memcpy(v.data() + len_at, &len, 8);
        return v.size() - start;
    }
};

// ---- bounded little-endian input ----
struct In {
    const uint8_t* p;
    uint64_t n;
    uint64_t pos = 0;
    std::string why;
    In(const uint8_t* data, uint64_t size) : p(data), n(size) {}
    bool need(uint64_t k, const char* what) {
        if (k > n - pos) {
            if (why.empty()) why = std::string(what) + " runs past the end of its record";
            return false;
        }
        return true;
    }
    bool u8(uint8_t* x, const char* what) {
        if (!need(1, what)) return false;
        *x = p[pos++];
        return true;
    }
    bool u16(uint16_t* x, const char* what) { return fixed(x, 2, what); }
    bool u32(uint32_t* x, const char* what) { return fixed(x, 4, what); }
    bool u64(uint64_t* x, const char* what) { return fixed(x, 8, what); }
    bool fixed(void* x, size_t k, const char* what) {
        if (!need(k, what)) return false;
        std::memcpy(x, p + pos, k);
        pos += k;
        return true;
    }
    bool str(std::string* s, const char* what) {
        uint32_t len = 0;
        if (!u32(&len, what) || !need(len, what)) return false;
        if (!caliper_net::valid_utf8((const char*)p + pos, len)) {
            why = std::string(what) + " is not valid UTF-8";
            return false;
        }
        s->assign((const char*)p + pos, len);
        pos += len;
        return true;
    }
    bool bytes32(std::string* s, const char* what) {
        uint32_t len = 0;
        if (!u32(&len, what) || !need(len, what)) return false;
        s->assign((const char*)p + pos, len);
        pos += len;
        return true;
    }
    bool kv(KeyValues* m, const char* what) {
        uint32_t bytes = 0;
        if (!u32(&bytes, what) || !need(bytes, what)) return false;
        const uint64_t end = pos + bytes;
        while (pos < end) {
            std::string k, v;
            In sub(p, end);
            sub.pos = pos;
            if (!sub.str(&k, what) || !sub.str(&v, what)) {
                why = sub.why.empty() ? std::string(what) + " is malformed" : sub.why;
                return false;
            }
            pos = sub.pos;
            m->emplace_back(std::move(k), std::move(v));
        }
        return true;
    }
    template <typename K>
    bool map_u64(std::vector<std::pair<K, uint64_t>>* m, const char* what) {
        uint32_t bytes = 0;
        if (!u32(&bytes, what) || !need(bytes, what)) return false;
        if (bytes % (sizeof(K) + 8) != 0) {
            why = std::string(what) + " has a length that is not a whole number of entries";
            return false;
        }
        const uint64_t count = bytes / (sizeof(K) + 8);
        m->reserve(m->size() + count);
        for (uint64_t i = 0; i < count; ++i) {
            K k;
            uint64_t v;
            std::memcpy(&k, p + pos, sizeof(K));
            std::memcpy(&v, p + pos + sizeof(K), 8);
            pos += sizeof(K) + 8;
            m->emplace_back(k, v);
        }
        return true;
    }
    bool fail(std::string* err) {
        if (err) *err = why.empty() ? "malformed record" : why;
        return false;
    }
};

}  // namespace

const char* op_name(uint8_t op) {
    switch (op) {
        case kHeader: return "Header";
        case kFooter: return "Footer";
        case kSchema: return "Schema";
        case kChannel: return "Channel";
        case kMessage: return "Message";
        case kChunk: return "Chunk";
        case kMessageIndex: return "MessageIndex";
        case kChunkIndex: return "ChunkIndex";
        case kAttachment: return "Attachment";
        case kAttachmentIndex: return "AttachmentIndex";
        case kStatistics: return "Statistics";
        case kMetadata: return "Metadata";
        case kMetadataIndex: return "MetadataIndex";
        case kSummaryOffset: return "SummaryOffset";
        case kDataEnd: return "DataEnd";
        case kPadding: return "Padding";
        default: return "unknown";
    }
}

const std::string* Channel::meta(const std::string& key) const {
    for (const auto& p : metadata)
        if (p.first == key) return &p.second;
    return nullptr;
}

const std::string* Metadata::find(const std::string& key) const {
    for (const auto& p : metadata)
        if (p.first == key) return &p.second;
    return nullptr;
}

// ---- writing ----------------------------------------------------------------------

size_t put_magic(std::vector<uint8_t>& out) {
    out.insert(out.end(), kMagic, kMagic + kMagicSize);
    return kMagicSize;
}

size_t put_header(std::vector<uint8_t>& out, const Header& h) {
    Out o(out);
    const size_t at = o.begin(kHeader);
    o.str(h.profile);
    o.str(h.library);
    return o.finish(at);
}

size_t put_footer(std::vector<uint8_t>& out, const Footer& f) {
    Out o(out);
    const size_t at = o.begin(kFooter);
    o.u64(f.summary_start);
    o.u64(f.summary_offset_start);
    o.u32(f.summary_crc);
    return o.finish(at);
}

size_t put_schema(std::vector<uint8_t>& out, const Schema& s) {
    Out o(out);
    const size_t at = o.begin(kSchema);
    o.u16(s.id);
    o.str(s.name);
    o.str(s.encoding);
    o.u32((uint32_t)s.data.size());
    o.raw(s.data.data(), s.data.size());
    return o.finish(at);
}

size_t put_channel(std::vector<uint8_t>& out, const Channel& c) {
    Out o(out);
    const size_t at = o.begin(kChannel);
    o.u16(c.id);
    o.u16(c.schema_id);
    o.str(c.topic);
    o.str(c.message_encoding);
    o.kv(c.metadata);
    return o.finish(at);
}

size_t put_message_head(std::vector<uint8_t>& out, const MessageHeader& m, uint64_t data_size) {
    Out o(out);
    o.u8(kMessage);
    o.u64(kMessageFields + data_size);
    o.u16(m.channel_id);
    o.u32(m.sequence);
    o.u64(m.log_time);
    o.u64(m.publish_time);
    return out.size() - o.start;
}

size_t put_chunk_head(std::vector<uint8_t>& out, const ChunkHeader& h) {
    Out o(out);
    o.u8(kChunk);
    o.u64(8 + 8 + 8 + 4 + 4 + h.compression.size() + 8 + h.records_size);
    o.u64(h.message_start_time);
    o.u64(h.message_end_time);
    o.u64(h.uncompressed_size);
    o.u32(h.uncompressed_crc);
    o.str(h.compression);
    o.u64(h.records_size);
    return out.size() - o.start;
}

size_t put_message_index(std::vector<uint8_t>& out, const MessageIndex& mi) {
    Out o(out);
    const size_t at = o.begin(kMessageIndex);
    o.u16(mi.channel_id);
    o.u32((uint32_t)(mi.entries.size() * 16));
    for (const auto& e : mi.entries) {
        o.u64(e.first);
        o.u64(e.second);
    }
    return o.finish(at);
}

size_t put_chunk_index(std::vector<uint8_t>& out, const ChunkIndex& ci) {
    Out o(out);
    const size_t at = o.begin(kChunkIndex);
    o.u64(ci.message_start_time);
    o.u64(ci.message_end_time);
    o.u64(ci.chunk_start_offset);
    o.u64(ci.chunk_length);
    o.u32((uint32_t)(ci.message_index_offsets.size() * 10));
    for (const auto& e : ci.message_index_offsets) {
        o.u16(e.first);
        o.u64(e.second);
    }
    o.u64(ci.message_index_length);
    o.str(ci.compression);
    o.u64(ci.compressed_size);
    o.u64(ci.uncompressed_size);
    return o.finish(at);
}

size_t put_attachment(std::vector<uint8_t>& out, const Attachment& a, const uint8_t* data, size_t n) {
    Out o(out);
    const size_t at = o.begin(kAttachment);
    const size_t fields = out.size();
    o.u64(a.log_time);
    o.u64(a.create_time);
    o.str(a.name);
    o.str(a.media_type);
    o.u64(n);
    o.raw(data, n);
    o.u32(crc32(out.data() + fields, out.size() - fields));
    return o.finish(at);
}

size_t put_attachment_index(std::vector<uint8_t>& out, const AttachmentIndex& ai) {
    Out o(out);
    const size_t at = o.begin(kAttachmentIndex);
    o.u64(ai.offset);
    o.u64(ai.length);
    o.u64(ai.log_time);
    o.u64(ai.create_time);
    o.u64(ai.data_size);
    o.str(ai.name);
    o.str(ai.media_type);
    return o.finish(at);
}

size_t put_statistics(std::vector<uint8_t>& out, const Statistics& s) {
    Out o(out);
    const size_t at = o.begin(kStatistics);
    o.u64(s.message_count);
    o.u16(s.schema_count);
    o.u32(s.channel_count);
    o.u32(s.attachment_count);
    o.u32(s.metadata_count);
    o.u32(s.chunk_count);
    o.u64(s.message_start_time);
    o.u64(s.message_end_time);
    o.u32((uint32_t)(s.channel_message_counts.size() * 10));
    for (const auto& e : s.channel_message_counts) {
        o.u16(e.first);
        o.u64(e.second);
    }
    return o.finish(at);
}

size_t put_metadata(std::vector<uint8_t>& out, const Metadata& m) {
    Out o(out);
    const size_t at = o.begin(kMetadata);
    o.str(m.name);
    o.kv(m.metadata);
    return o.finish(at);
}

size_t put_metadata_index(std::vector<uint8_t>& out, const MetadataIndex& mi) {
    Out o(out);
    const size_t at = o.begin(kMetadataIndex);
    o.u64(mi.offset);
    o.u64(mi.length);
    o.str(mi.name);
    return o.finish(at);
}

size_t put_summary_offset(std::vector<uint8_t>& out, const SummaryOffset& so) {
    Out o(out);
    const size_t at = o.begin(kSummaryOffset);
    o.u8(so.group_opcode);
    o.u64(so.group_start);
    o.u64(so.group_length);
    return o.finish(at);
}

size_t put_data_end(std::vector<uint8_t>& out, uint32_t data_section_crc) {
    Out o(out);
    const size_t at = o.begin(kDataEnd);
    o.u32(data_section_crc);
    return o.finish(at);
}

size_t put_padding(std::vector<uint8_t>& out, uint64_t total) {
    Out o(out);
    o.u8(kPadding);
    o.u64(total - kRecordHead);
    out.resize(out.size() + (size_t)(total - kRecordHead), 0);
    return out.size() - o.start;
}

// ---- reading ----------------------------------------------------------------------

Step next_record(const uint8_t* data, uint64_t size, uint64_t* pos, RecordView* out, std::string* why,
                 uint64_t limit) {
    if (*pos == size) return Step::kEnd;
    if (*pos > size || size - *pos < kRecordHead) {
        if (why) *why = "a record header at offset " + std::to_string(*pos) + " runs past the end";
        return Step::kTruncated;
    }
    const uint8_t op = data[*pos];
    uint64_t len = 0;
    std::memcpy(&len, data + *pos + 1, 8);
    const uint64_t left = size - *pos - kRecordHead;
    if (len > left) {
        if (why)
            *why = std::string("the ") + op_name(op) + " record at offset " + std::to_string(*pos) + " declares " +
                   std::to_string(len) + " bytes, " + std::to_string(left) + " remain";
        return Step::kTruncated;
    }
    if (limit && len > limit) {
        if (why)
            *why = std::string("the ") + op_name(op) + " record at offset " + std::to_string(*pos) + " declares " +
                   std::to_string(len) + " bytes, more than the limit of " + std::to_string(limit);
        return Step::kTruncated;
    }
    out->op = op;
    out->offset = *pos;
    out->length = len;
    out->body = data + *pos + kRecordHead;
    *pos += kRecordHead + len;
    return Step::kRecord;
}

bool parse_header(const RecordView& r, Header* out, std::string* err) {
    In in(r.body, r.length);
    if (!in.str(&out->profile, "Header.profile") || !in.str(&out->library, "Header.library")) return in.fail(err);
    return true;
}

bool parse_footer(const RecordView& r, Footer* out, std::string* err) {
    if (r.length != 20) {
        if (err) *err = "the Footer record has " + std::to_string(r.length) + " bytes, not 20";
        return false;
    }
    In in(r.body, r.length);
    in.u64(&out->summary_start, "Footer");
    in.u64(&out->summary_offset_start, "Footer");
    in.u32(&out->summary_crc, "Footer");
    return true;
}

bool parse_schema(const RecordView& r, Schema* out, std::string* err) {
    In in(r.body, r.length);
    if (!in.u16(&out->id, "Schema.id") || !in.str(&out->name, "Schema.name") ||
        !in.str(&out->encoding, "Schema.encoding") || !in.bytes32(&out->data, "Schema.data"))
        return in.fail(err);
    if (out->id == 0) {
        if (err) *err = "a Schema record has the reserved id 0";
        return false;
    }
    return true;
}

bool parse_channel(const RecordView& r, Channel* out, std::string* err) {
    In in(r.body, r.length);
    if (!in.u16(&out->id, "Channel.id") || !in.u16(&out->schema_id, "Channel.schema_id") ||
        !in.str(&out->topic, "Channel.topic") || !in.str(&out->message_encoding, "Channel.message_encoding") ||
        !in.kv(&out->metadata, "Channel.metadata"))
        return in.fail(err);
    return true;
}

bool parse_message(const RecordView& r, MessageHeader* out, std::string* err) {
    In in(r.body, r.length);
    if (!in.u16(&out->channel_id, "Message") || !in.u32(&out->sequence, "Message") ||
        !in.u64(&out->log_time, "Message") || !in.u64(&out->publish_time, "Message"))
        return in.fail(err);
    return true;
}

bool parse_chunk(const RecordView& r, ChunkHeader* out, std::string* err) {
    In in(r.body, r.length);
    if (!in.u64(&out->message_start_time, "Chunk") || !in.u64(&out->message_end_time, "Chunk") ||
        !in.u64(&out->uncompressed_size, "Chunk") || !in.u32(&out->uncompressed_crc, "Chunk") ||
        !in.str(&out->compression, "Chunk.compression") || !in.u64(&out->records_size, "Chunk.records"))
        return in.fail(err);
    if (out->records_size != r.length - in.pos) {
        if (err)
            *err = "the Chunk record at offset " + std::to_string(r.offset) + " declares " +
                   std::to_string(out->records_size) + " bytes of records, its record holds " +
                   std::to_string(r.length - in.pos);
        return false;
    }
    out->records_offset = in.pos;
    return true;
}

bool parse_message_index(const RecordView& r, MessageIndex* out, std::string* err) {
    In in(r.body, r.length);
    uint32_t bytes = 0;
    if (!in.u16(&out->channel_id, "MessageIndex") || !in.u32(&bytes, "MessageIndex.records") ||
        !in.need(bytes, "MessageIndex.records"))
        return in.fail(err);
    if (bytes % 16) {
        if (err) *err = "MessageIndex.records is not a whole number of entries";
        return false;
    }
    out->entries.resize(bytes / 16);
    for (auto& e : out->entries) {
        in.u64(&e.first, "MessageIndex");
        in.u64(&e.second, "MessageIndex");
    }
    return true;
}

bool parse_chunk_index(const RecordView& r, ChunkIndex* out, std::string* err) {
    In in(r.body, r.length);
    if (!in.u64(&out->message_start_time, "ChunkIndex") || !in.u64(&out->message_end_time, "ChunkIndex") ||
        !in.u64(&out->chunk_start_offset, "ChunkIndex") || !in.u64(&out->chunk_length, "ChunkIndex") ||
        !in.map_u64<uint16_t>(&out->message_index_offsets, "ChunkIndex.message_index_offsets") ||
        !in.u64(&out->message_index_length, "ChunkIndex") || !in.str(&out->compression, "ChunkIndex.compression") ||
        !in.u64(&out->compressed_size, "ChunkIndex") || !in.u64(&out->uncompressed_size, "ChunkIndex"))
        return in.fail(err);
    return true;
}

bool parse_attachment(const RecordView& r, Attachment* out, std::string* err) {
    In in(r.body, r.length);
    if (!in.u64(&out->log_time, "Attachment") || !in.u64(&out->create_time, "Attachment") ||
        !in.str(&out->name, "Attachment.name") || !in.str(&out->media_type, "Attachment.media_type") ||
        !in.u64(&out->data_size, "Attachment.data") || !in.need(out->data_size, "Attachment.data"))
        return in.fail(err);
    out->data_offset = in.pos;
    in.pos += out->data_size;
    const uint64_t crc_at = in.pos;
    if (!in.u32(&out->crc, "Attachment.crc")) return in.fail(err);
    out->computed_crc = crc32(r.body, (size_t)crc_at);
    return true;
}

bool parse_attachment_index(const RecordView& r, AttachmentIndex* out, std::string* err) {
    In in(r.body, r.length);
    if (!in.u64(&out->offset, "AttachmentIndex") || !in.u64(&out->length, "AttachmentIndex") ||
        !in.u64(&out->log_time, "AttachmentIndex") || !in.u64(&out->create_time, "AttachmentIndex") ||
        !in.u64(&out->data_size, "AttachmentIndex") || !in.str(&out->name, "AttachmentIndex.name") ||
        !in.str(&out->media_type, "AttachmentIndex.media_type"))
        return in.fail(err);
    return true;
}

bool parse_statistics(const RecordView& r, Statistics* out, std::string* err) {
    In in(r.body, r.length);
    if (!in.u64(&out->message_count, "Statistics") || !in.u16(&out->schema_count, "Statistics") ||
        !in.u32(&out->channel_count, "Statistics") || !in.u32(&out->attachment_count, "Statistics") ||
        !in.u32(&out->metadata_count, "Statistics") || !in.u32(&out->chunk_count, "Statistics") ||
        !in.u64(&out->message_start_time, "Statistics") || !in.u64(&out->message_end_time, "Statistics") ||
        !in.map_u64<uint16_t>(&out->channel_message_counts, "Statistics.channel_message_counts"))
        return in.fail(err);
    return true;
}

bool parse_metadata(const RecordView& r, Metadata* out, std::string* err) {
    In in(r.body, r.length);
    if (!in.str(&out->name, "Metadata.name") || !in.kv(&out->metadata, "Metadata.metadata")) return in.fail(err);
    return true;
}

bool parse_metadata_index(const RecordView& r, MetadataIndex* out, std::string* err) {
    In in(r.body, r.length);
    if (!in.u64(&out->offset, "MetadataIndex") || !in.u64(&out->length, "MetadataIndex") ||
        !in.str(&out->name, "MetadataIndex.name"))
        return in.fail(err);
    return true;
}

bool parse_summary_offset(const RecordView& r, SummaryOffset* out, std::string* err) {
    In in(r.body, r.length);
    if (!in.u8(&out->group_opcode, "SummaryOffset") || !in.u64(&out->group_start, "SummaryOffset") ||
        !in.u64(&out->group_length, "SummaryOffset"))
        return in.fail(err);
    return true;
}

bool parse_data_end(const RecordView& r, uint32_t* crc, std::string* err) {
    if (r.length != 4) {
        if (err) *err = "the DataEnd record has " + std::to_string(r.length) + " bytes, not 4";
        return false;
    }
    std::memcpy(crc, r.body, 4);
    return true;
}

bool padding_is_zeros(const RecordView& r) {
    for (uint64_t i = 0; i < r.length; ++i)
        if (r.body[i]) return false;
    return true;
}

}  // namespace mcap
}  // namespace caliper_rec
