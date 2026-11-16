#pragma once
// mcap.h: the records of the MCAP container format (the public specification,
// major version 0) that Caliper's recordings use, written and read by Caliper's
// own code. design/recordings.md describes the recording file; this layer knows
// nothing of it beyond the private padding record, opcode 0xCA.
//
// Writing: each put_* appends one whole record, its opcode, its u64 length and
// its fields, to a byte vector, and returns the bytes it appended. A Message or
// a Chunk record is written as a head (put_message_head, put_chunk_head) that
// the caller follows with the payload, so that a large frame is never copied.
//
// Reading: next_record() steps over one record of a byte range and checks that
// its length fits in the bytes left, before anything is parsed or allocated.
// Each parse_* reads one record's content, checks every length against the
// content's bounds and that every string is valid UTF-8, and ignores fields
// appended after the ones it knows, as the specification asks of readers
// (except for Message, DataEnd and Footer, which are never extended).
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace caliper_rec {
namespace mcap {

constexpr uint8_t kMagic[8] = {0x89, 'M', 'C', 'A', 'P', 0x30, '\r', '\n'};
constexpr size_t kMagicSize = 8;
constexpr size_t kRecordHead = 9;          // opcode + u64 length
constexpr size_t kMessageFields = 22;      // channel_id, sequence, log_time, publish_time

enum Op : uint8_t {
    kHeader = 0x01,
    kFooter = 0x02,
    kSchema = 0x03,
    kChannel = 0x04,
    kMessage = 0x05,
    kChunk = 0x06,
    kMessageIndex = 0x07,
    kChunkIndex = 0x08,
    kAttachment = 0x09,
    kAttachmentIndex = 0x0A,
    kStatistics = 0x0B,
    kMetadata = 0x0C,
    kMetadataIndex = 0x0D,
    kSummaryOffset = 0x0E,
    kDataEnd = 0x0F,
    kPadding = 0xCA,   // Caliper's private record: zeros that align a large frame
};

const char* op_name(uint8_t op);

using KeyValues = std::vector<std::pair<std::string, std::string>>;

struct Header {
    std::string profile, library;
};
struct Footer {
    uint64_t summary_start = 0, summary_offset_start = 0;
    uint32_t summary_crc = 0;
};
struct Schema {
    uint16_t id = 0;
    std::string name, encoding, data;
    bool operator==(const Schema& o) const {
        return id == o.id && name == o.name && encoding == o.encoding && data == o.data;
    }
};
struct Channel {
    uint16_t id = 0, schema_id = 0;
    std::string topic, message_encoding;
    KeyValues metadata;   // written in the order given
    bool operator==(const Channel& o) const {
        return id == o.id && schema_id == o.schema_id && topic == o.topic && message_encoding == o.message_encoding &&
               metadata == o.metadata;
    }
    const std::string* meta(const std::string& key) const;
};
struct MessageHeader {
    uint16_t channel_id = 0;
    uint32_t sequence = 0;
    uint64_t log_time = 0, publish_time = 0;
};
struct ChunkHeader {
    uint64_t message_start_time = 0, message_end_time = 0, uncompressed_size = 0;
    uint32_t uncompressed_crc = 0;
    std::string compression;
    uint64_t records_size = 0;     // the length prefix of `records`
    uint64_t records_offset = 0;   // parsed: where `records` starts in the record's content
};
struct MessageIndex {
    uint16_t channel_id = 0;
    std::vector<std::pair<uint64_t, uint64_t>> entries;   // (log_time, offset in the uncompressed records)
};
struct ChunkIndex {
    uint64_t message_start_time = 0, message_end_time = 0, chunk_start_offset = 0, chunk_length = 0;
    std::vector<std::pair<uint16_t, uint64_t>> message_index_offsets;
    uint64_t message_index_length = 0;
    std::string compression;
    uint64_t compressed_size = 0, uncompressed_size = 0;
};
struct Attachment {
    uint64_t log_time = 0, create_time = 0;
    std::string name, media_type;
    uint64_t data_offset = 0, data_size = 0;   // parsed: where the data lies in the record's content
    uint32_t crc = 0;
    uint32_t computed_crc = 0;                 // parsed: the CRC of the fields before `crc`
};
struct AttachmentIndex {
    uint64_t offset = 0, length = 0, log_time = 0, create_time = 0, data_size = 0;
    std::string name, media_type;
};
struct Statistics {
    uint64_t message_count = 0;
    uint16_t schema_count = 0;
    uint32_t channel_count = 0, attachment_count = 0, metadata_count = 0, chunk_count = 0;
    uint64_t message_start_time = 0, message_end_time = 0;
    std::vector<std::pair<uint16_t, uint64_t>> channel_message_counts;
};
struct Metadata {
    std::string name;
    KeyValues metadata;
    const std::string* find(const std::string& key) const;
};
struct MetadataIndex {
    uint64_t offset = 0, length = 0;
    std::string name;
};
struct SummaryOffset {
    uint8_t group_opcode = 0;
    uint64_t group_start = 0, group_length = 0;
};

// ---- writing ----------------------------------------------------------------------
size_t put_magic(std::vector<uint8_t>& out);
size_t put_header(std::vector<uint8_t>& out, const Header& h);
size_t put_footer(std::vector<uint8_t>& out, const Footer& f);
size_t put_schema(std::vector<uint8_t>& out, const Schema& s);
size_t put_channel(std::vector<uint8_t>& out, const Channel& c);
// The opcode, the length (22 + data_size) and the fields; the caller appends the data.
size_t put_message_head(std::vector<uint8_t>& out, const MessageHeader& m, uint64_t data_size);
// The opcode, the length and the fields up to and including the records' length
// prefix, from h.records_size; the caller appends the records.
size_t put_chunk_head(std::vector<uint8_t>& out, const ChunkHeader& h);
// Bytes of a chunk record before its records, for a compression string of `compression_len` bytes.
constexpr size_t chunk_head_size(size_t compression_len) { return kRecordHead + 8 + 8 + 8 + 4 + 4 + compression_len + 8; }
size_t put_message_index(std::vector<uint8_t>& out, const MessageIndex& mi);
size_t put_chunk_index(std::vector<uint8_t>& out, const ChunkIndex& ci);
// Computes and writes the CRC over the fields and the data.
size_t put_attachment(std::vector<uint8_t>& out, const Attachment& a, const uint8_t* data, size_t n);
size_t put_attachment_index(std::vector<uint8_t>& out, const AttachmentIndex& ai);
size_t put_statistics(std::vector<uint8_t>& out, const Statistics& s);
size_t put_metadata(std::vector<uint8_t>& out, const Metadata& m);
size_t put_metadata_index(std::vector<uint8_t>& out, const MetadataIndex& mi);
size_t put_summary_offset(std::vector<uint8_t>& out, const SummaryOffset& so);
size_t put_data_end(std::vector<uint8_t>& out, uint32_t data_section_crc);
// A padding record of `total` bytes in all (at least kRecordHead): the opcode,
// the length and total - 9 zeros.
size_t put_padding(std::vector<uint8_t>& out, uint64_t total);

// ---- reading ----------------------------------------------------------------------
struct RecordView {
    uint8_t op = 0;
    uint64_t offset = 0;        // of the opcode, in the range given to next_record()
    uint64_t length = 0;        // of the content
    const uint8_t* body = nullptr;
    uint64_t end() const { return offset + kRecordHead + length; }
};

enum class Step {
    kRecord,      // *out is the record at *pos; *pos moved past it
    kEnd,         // *pos == size
    kTruncated,   // a record header or content runs past the end (*pos unchanged)
};

// One record of [data, data + size) at *pos. `limit` bounds a record's content
// (0: no bound beyond the bytes left); a longer one reads as kTruncated with
// *why set, which a reader treats as damage.
Step next_record(const uint8_t* data, uint64_t size, uint64_t* pos, RecordView* out, std::string* why,
                 uint64_t limit = 0);

bool parse_header(const RecordView& r, Header* out, std::string* err);
bool parse_footer(const RecordView& r, Footer* out, std::string* err);
bool parse_schema(const RecordView& r, Schema* out, std::string* err);
bool parse_channel(const RecordView& r, Channel* out, std::string* err);
// The data of a message is [r.body + kMessageFields, r.end()).
bool parse_message(const RecordView& r, MessageHeader* out, std::string* err);
bool parse_chunk(const RecordView& r, ChunkHeader* out, std::string* err);
bool parse_message_index(const RecordView& r, MessageIndex* out, std::string* err);
bool parse_chunk_index(const RecordView& r, ChunkIndex* out, std::string* err);
// Computes the CRC of the fields before `crc` into out->computed_crc.
bool parse_attachment(const RecordView& r, Attachment* out, std::string* err);
bool parse_attachment_index(const RecordView& r, AttachmentIndex* out, std::string* err);
bool parse_statistics(const RecordView& r, Statistics* out, std::string* err);
bool parse_metadata(const RecordView& r, Metadata* out, std::string* err);
bool parse_metadata_index(const RecordView& r, MetadataIndex* out, std::string* err);
bool parse_summary_offset(const RecordView& r, SummaryOffset* out, std::string* err);
bool parse_data_end(const RecordView& r, uint32_t* crc, std::string* err);
// A padding record holds zeros only.
bool padding_is_zeros(const RecordView& r);

}  // namespace mcap
}  // namespace caliper_rec
