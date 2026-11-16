#pragma once
// segment_writer.h: one segment of a recording, a complete MCAP file
// (design/recordings.md, "The file", "Alignment", "Compression").
//
// open() writes the magic, the header (profile "caliper"), every schema and
// channel record known so far and the segment's caliper.segment metadata. Each
// message then goes either into the open chunk of small frames, compressed
// with zstd when the chunk closes at 1 MiB of records, or, for a frame of 64
// KiB or more, raw and alone into a chunk of its own after a padding record
// that puts the frame's largest section on a 16 KiB boundary of the file. A
// schema or channel record this segment has not written yet goes into the
// chunk just before the first message that needs it. Each chunk is followed by
// its message index records. finish() writes the final index attachment, the
// optional caliper.segment_end metadata, the DataEnd record, the summary
// (schemas, channels, statistics, chunk indexes, attachment indexes, metadata
// indexes, grouped and listed in the summary offsets), the footer and the
// closing magic, and syncs once.
//
// The writer only appends. Every byte goes through the running CRC of the data
// section, and a large frame is read once, for both CRCs, and written from the
// caller's memory without a copy. Commit points, syncs and the lock are the
// recorder's: this class syncs only when asked, and counts each sync.
#include "recording/crc32.h"
#include "recording/file_io.h"
#include "recording/mcap.h"

#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace caliper_rec {

struct SegmentOptions {
    std::string path;                       // the segment's file; must not exist
    std::string library;                    // Header.library
    std::vector<mcap::Schema> schemas;      // written in the preamble
    std::vector<mcap::Channel> channels;    // written in the preamble
    mcap::Metadata segment_meta;            // caliper.segment
    int zstd_level = 1;
    uint64_t chunk_bytes = 1ull << 20;      // a chunk of small frames closes at this many bytes of records
    uint64_t large_frame = 64ull << 10;     // a frame of this size or more goes raw into a chunk of its own
    uint64_t align = 16ull << 10;           // where a large frame's largest section starts in the file
    bool lock = false;                      // take the writer's lock on this file (a single-file recording)
    bool full_sync = false;                 // F_FULLFSYNC instead of fsync
    SyncCounter* syncs = nullptr;
};

// What the summary of a segment lists, for summary_tail().
struct SummaryParts {
    uint64_t data_end_offset = 0;           // where the DataEnd record goes
    uint32_t data_crc = 0;                  // of every byte before it
    std::vector<mcap::Schema> schemas;      // those in the data section, by id
    std::vector<mcap::Channel> channels;
    mcap::Statistics statistics;
    std::vector<mcap::ChunkIndex> chunk_indexes;
    std::vector<mcap::AttachmentIndex> attachment_indexes;
    std::vector<mcap::MetadataIndex> metadata_indexes;
};

// The end of a segment from its DataEnd record to the closing magic: the
// summary grouped by opcode, the summary offsets and the footer with its CRC.
// The writer's finish() and recovery both end a segment with it.
std::vector<uint8_t> summary_tail(const SummaryParts& parts);

// Where a frame was put.
struct Placement {
    uint32_t chunk = 0;      // the chunk's number in the segment
    uint32_t offset = 0;     // the frame's offset in the chunk's uncompressed records
    uint64_t file_offset = 0;   // the frame's offset in the file, for a raw chunk; 0 in a compressed one
};

class SegmentWriter {
public:
    SegmentWriter() = default;
    SegmentWriter(const SegmentWriter&) = delete;
    SegmentWriter& operator=(const SegmentWriter&) = delete;

    // Creates the file (refused when it exists or, with options.lock, when its
    // lock is taken: *locked) and writes everything up to the base commit point.
    bool open(const SegmentOptions& options, bool* locked, std::string* err);
    bool is_open() const { return file_.valid(); }

    // Makes a schema or channel known; its record is written before the first
    // message that uses it (a channel's schema first).
    void add_schema(const mcap::Schema& s);
    void add_channel(const mcap::Channel& c);

    // Appends one message whose data is the frame [frame, frame + n); `section`
    // is the offset of the frame's largest section, aligned for a large frame.
    bool add_message(const mcap::MessageHeader& h, const uint8_t* frame, size_t n, uint64_t section, Placement* at,
                     std::string* err);
    // Closes the open chunk of small frames, if it holds a message.
    bool close_chunk(std::string* err);
    // An attachment or a metadata record at the end of the file (after close_chunk()).
    bool add_attachment(const std::string& name, const std::string& media_type, uint64_t log_time,
                        const std::vector<uint8_t>& data, std::string* err);
    bool add_metadata(const mcap::Metadata& m, std::string* err);
    bool sync(std::string* err);
    // The final index, the optional caliper.segment_end metadata, the summary,
    // the footer, and one sync unless `sync` is false; the descriptor stays
    // open, holding the file's lock, until abandon().
    bool finish(const std::vector<uint8_t>* final_index, const mcap::Metadata* segment_end, uint64_t log_time,
                bool sync, std::string* err);
    void abandon() { file_.close(); }

    uint64_t bytes_written() const { return offset_; }
    uint64_t open_chunk_bytes() const { return chunk_.size(); }
    uint32_t chunk_count() const { return (uint32_t)chunk_indexes_.size(); }
    const std::vector<mcap::ChunkIndex>& chunk_indexes() const { return chunk_indexes_; }
    uint64_t message_count() const { return message_count_; }
    const std::string& path() const { return opt_.path; }

private:
    bool write(const void* p, size_t n, std::string* err);
    bool write_large(const std::vector<uint8_t>& head, const uint8_t* frame, size_t n, uint32_t frame_crc,
                     std::string* err);
    // The schema and channel records the channel still needs in this segment.
    void prefix_for(uint16_t channel, std::vector<uint8_t>* out, std::vector<uint16_t>* schemas,
                    std::vector<uint16_t>* channels);
    void mark_written(const std::vector<uint16_t>& schemas, const std::vector<uint16_t>& channels);
    void note_message(uint16_t channel, uint64_t log_time);

    SegmentOptions opt_;
    File file_;
    uint64_t offset_ = 0;          // bytes in the file
    Crc32 data_crc_;               // of every byte written, until DataEnd

    std::map<uint16_t, mcap::Schema> schemas_;
    std::map<uint16_t, mcap::Channel> channels_;
    std::set<uint16_t> schemas_written_, channels_written_;

    // The open chunk of small frames.
    std::vector<uint8_t> chunk_;
    uint64_t chunk_start_ = 0, chunk_end_ = 0;
    bool chunk_has_message_ = false;
    std::map<uint16_t, std::vector<std::pair<uint64_t, uint64_t>>> chunk_msg_index_;

    std::vector<mcap::ChunkIndex> chunk_indexes_;
    std::vector<mcap::AttachmentIndex> attachment_indexes_;
    std::vector<mcap::MetadataIndex> metadata_indexes_;
    uint64_t message_count_ = 0;
    bool any_message_ = false;
    uint64_t min_time_ = 0, max_time_ = 0;
    std::map<uint16_t, uint64_t> channel_counts_;
};

}  // namespace caliper_rec
