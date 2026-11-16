#pragma once
// segment_reader.h: one segment of a recording read back (design/recordings.md,
// "Limits of the format", "The timeline and keyframe index", "Guarantees").
//
// A finished segment, with its footer, is read through its summary: the chunk
// indexes, the caliper.segment metadata and the final index attachment, which
// is used only when its chunk offsets equal the summary's chunk indexes;
// otherwise the reader rebuilds the index by reading every chunk's messages. A
// segment without a valid footer, one still being written or one whose writer
// died, is read by a linear scan that stops at the last commit point: the end
// of the newest index delta (or final index) that names exactly the chunks the
// scan found since the previous one. Nothing past it is visible, so a tailing
// reader sees all of a commit or none of it.
//
// Every length is checked against the bytes left before anything is parsed or
// allocated; a chunk is at most 80 MiB compressed and uncompressed, raw or
// zstd; a padding record holds zeros; unknown opcodes are skipped. A frame is
// returned after checking that the message record around it matches its index
// entry, that its chunk's CRC matches (once per chunk) and that it passes the
// protocol's frame checks. The class is not thread-safe.
#include "recording/file_io.h"
#include "recording/index.h"
#include "recording/mcap.h"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace caliper_rec {

enum class ReadError {
    kNone,
    kIo,
    kNotMcap,      // no MCAP magic
    kForeign,      // MCAP of another profile, or channels that are not Caliper's
    kDamaged,      // a check of the format failed
    kUnsupported,  // a compression other than none and zstd
    kEmpty,        // torn before its first commit point
    kLocked,       // a writer holds the recording's lock
};

struct ReadLimits {
    uint64_t max_chunk = 80ull << 20;       // compressed and uncompressed bytes of a chunk
    uint64_t index_budget = 1ull << 30;     // bytes of a raw index
    uint64_t chunk_cache = 256ull << 20;    // decompressed chunks kept
    bool check_frames = true;               // the protocol's frame checks on each frame read
};

struct ChunkInfo {
    uint64_t offset = 0;                    // of the chunk record
    uint64_t length = 0;                    // of the whole record
    mcap::ChunkHeader header;
    uint64_t records_at = 0;                // file offset of the records
    std::vector<std::pair<uint16_t, uint64_t>> message_indexes;   // channel -> offset of its MessageIndex record
    uint64_t message_index_length = 0;
};

// A frame's bytes, which `keep` keeps alive: a mapping of the file for a raw
// chunk (no copy), or a decompressed chunk.
struct FrameRef {
    const uint8_t* data = nullptr;
    size_t size = 0;
    std::shared_ptr<const void> keep;
};

// A commit point the linear scan accepted, with the sizes of what was visible
// there, so that recovery can cut back to an earlier one.
struct CommitMark {
    uint64_t end = 0;
    size_t chunks = 0, entries = 0, transforms = 0, keyframes = 0, entities = 0, attachments = 0, metadata = 0;
};

// What the linear scan found, which recovery uses.
struct ScanState {
    uint64_t pos = mcap::kMagicSize;        // the next record to read
    bool header_seen = false;
    bool data_end_seen = false;
    bool stopped = false;                   // damage found: nothing after `pos` is read
    std::string stop_reason;
    uint64_t base_point = 0;                // the end of the caliper.segment metadata
    uint64_t commit_end = 0;                // the end of the last commit point (0: none yet)
    size_t committed_chunks = 0;
    std::vector<ChunkInfo> chunks;          // committed, then pending
    std::vector<std::pair<uint64_t, mcap::Schema>> schemas;     // top-level, with their offsets
    std::vector<std::pair<uint64_t, mcap::Channel>> channels;
    std::vector<CommitMark> commits;        // the base point first
    std::vector<mcap::AttachmentIndex> attachments;   // the index attachments up to the commit point
    std::vector<mcap::MetadataIndex> metadata;        // metadata records up to the commit point
    size_t committed_attachments = 0, committed_metadata = 0;
};

class SegmentReader {
public:
    struct Options {
        ReadLimits limits;
        bool allow_scan_rebuild = true;     // rebuild an index that is missing or stale
    };

    // Maps and reads the segment at `path`.
    static std::unique_ptr<SegmentReader> open(const std::string& path, const Options& options, std::string* err,
                                               ReadError* code = nullptr);
    // A segment still being written: maps what was added and reads the commits
    // that arrived. True when nothing went wrong (also when nothing changed).
    bool refresh(std::string* err, ReadError* code = nullptr);

    bool complete() const { return complete_; }
    bool rebuilt() const { return rebuilt_; }          // the index was rebuilt by reading the chunks
    const std::string& path() const { return path_; }
    const mcap::Header& header() const { return header_; }
    const mcap::Metadata& segment_meta() const { return segment_meta_; }
    bool has_segment_end() const { return has_segment_end_; }
    const std::string& next_segment() const { return next_segment_; }
    // What is visible: the final index, or the merged deltas up to the last commit.
    const SegmentIndex& index() const { return index_; }
    const std::vector<ChannelDef>& channels() const { return channels_; }
    const std::vector<ChunkInfo>& chunks() const { return chunks_; }
    uint64_t visible_end() const { return visible_end_; }
    uint64_t file_size() const { return map_ ? map_->size() : 0; }
    const ScanState& scan() const { return scan_; }
    std::shared_ptr<Mapping> mapping() const { return map_; }

    // The frame of an entry of index().
    bool frame(const Entry& e, FrameRef* out, std::string* err) const;
    // The records of a chunk, uncompressed and CRC-checked.
    bool chunk_records(size_t chunk, FrameRef* out, std::string* err) const;

private:
    SegmentReader() = default;
    bool read_complete(std::string* err, ReadError* code, bool* usable);
    bool scan_more(std::string* err, ReadError* code);
    bool accept_index(const SegmentIndex& idx, uint64_t end, std::string* why);
    bool rebuild_from_chunks(std::string* err, ReadError* code);
    bool add_channel(const mcap::Channel& c, std::string* why);
    bool check_chunk(const mcap::ChunkHeader& h, ReadError* code, std::string* why) const;

    std::string path_;
    Options opt_;
    std::shared_ptr<Mapping> map_;
    bool complete_ = false;
    bool rebuilt_ = false;
    mcap::Header header_;
    mcap::Metadata segment_meta_;
    bool has_segment_end_ = false;
    std::string next_segment_;
    std::map<uint16_t, mcap::Schema> schemas_;
    std::map<uint16_t, ChannelDef> channel_map_;
    std::vector<ChannelDef> channels_;
    std::vector<ChunkInfo> chunks_;          // visible chunks
    SegmentIndex index_;
    uint64_t visible_end_ = 0;
    ScanState scan_;

    struct CacheEntry {
        std::shared_ptr<std::vector<uint8_t>> data;
        uint64_t used = 0;
    };
    mutable std::map<size_t, CacheEntry> cache_;
    mutable uint64_t cache_bytes_ = 0, cache_clock_ = 0;
    mutable std::vector<bool> crc_ok_;
};

// The value of a key of the caliper.segment metadata, or "".
std::string meta_value(const mcap::Metadata& m, const std::string& key);

}  // namespace caliper_rec
