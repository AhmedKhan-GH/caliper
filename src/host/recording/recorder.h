#pragma once
// recorder.h: the C++ recorder of design/recordings.md. It takes frames of
// wire protocol 3.2 as a subscriber receives them and writes them unchanged,
// one MCAP message each, into a recording: one file while it is smaller than
// the segment limit, then a folder of segments with a manifest.
//
// A frame goes on the channel of its view (or of its scene, or of its entity
// part, or of the session), with log_time its `time` stamp, publish_time its
// receive time and sequence its ordinal on the channel; the index entry keeps
// its stamp on every timeline. Items join the recording at commit points: a
// commit closes the open chunk, syncs as the sync mode asks and then writes a
// delta of the index, so a tailing reader sees all of a commit or none of it.
// The cadence: `kInterval` commits every sync_seconds and syncs at each commit;
// `kCommit` commits at every chunk close; `kNone` commits every second and
// never syncs. A commit also happens at a roll-over and at the close.
//
// One writer per recording: the file of a single-file recording, or LOCK in its
// folder, is held with an exclusive lock while the recorder lives. The class
// is not thread-safe; a writer thread owns it (Caliper LIB's route, the hub,
// the app). Nothing here starts recording on its own: a recorder exists only
// when its owner creates one, which is when a person starts recording.
#include "net/json.h"
#include "recording/file_io.h"
#include "recording/frame_info.h"
#include "recording/index.h"
#include "recording/index_builder.h"
#include "recording/manifest.h"
#include "recording/segment_writer.h"

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace caliper_rec {

enum class SyncMode { kInterval, kCommit, kNone };

// Where compaction runs (design/recordings.md, "When the budget is reached").
enum class CompactionMode {
    kInline,     // at commit points, on the caller's thread: at most one segment rewritten per commit
    kExternal,   // by the owner's thread through plan_compaction(), run_compaction() and
                 // finish_compaction(), beside the writer (AsyncRecorder)
};

struct RecorderOptions {
    std::string path;                  // ends with ".mcap" and does not exist yet
    std::string title;
    std::string recorder = "lib";      // lib, hub or app
    std::string software;              // the recording software and its version, after the recorder kind
    caliper_net::Json session;         // the session's identity, or null
    caliper_net::Json settings;        // what the owner adds to the settings (rates, data views), or null
    uint64_t budget = 4ull << 30;
    uint64_t segment_limit = 0;        // 0: 1 GiB, or a quarter of the budget when that is smaller
    uint32_t horizon = 1024;           // thinning's horizon
    SyncMode sync = SyncMode::kInterval;
    double sync_seconds = 1.0;         // kInterval: 0.1 to 3,600
    bool full = false;                 // F_FULLFSYNC instead of fsync on macOS
    uint64_t limit_bytes = 0;          // a hard ceiling on the bytes of the recording; 0: none
    int zstd_level = 1;
    uint64_t chunk_bytes = 1ull << 20;
    uint64_t large_frame = 64ull << 10;
    uint64_t align = 16ull << 10;
    KeyframePolicy keyframes;
    std::string uid;                   // 32 hex digits; empty: random
    std::function<int64_t()> clock;    // the wall clock, ns since the epoch; empty: the system clock
    CompactionMode compaction = CompactionMode::kInline;
};

// One rewrite of a closed segment, planned under the recorder's lock, run
// without it and finished under it again.
struct CompactionJob {
    enum class Kind { kThin, kDropOldest };
    Kind kind = Kind::kThin;
    std::vector<uint32_t> segments;      // kThin: one; kDropOldest: the candidates, oldest first
    std::vector<std::string> paths;
    uint64_t horizon = 1024;
    std::vector<uint32_t> counts;        // per channel, the items recorded so far (N of the band rule)
    SegmentOptions writer;               // the template of the rewritten segment's writer
    // Results of run_compaction().
    bool changed = false;
    uint32_t segment = 0;                // the segment rewritten
    std::string tmp;
    uint64_t old_size = 0, new_size = 0, kept = 0, dropped = 0;
};

struct RecorderStats {
    uint64_t items = 0;
    uint64_t bytes = 0;                // in all segments now
    uint64_t written = 0;              // every byte written to segment files, rewrites by compaction included
    uint64_t segments = 0;
    uint64_t commits = 0;
    uint64_t file_syncs = 0;           // durability calls on files, data and manifest
    uint64_t dir_syncs = 0;            // durability calls on folders
    uint32_t horizon = 0;              // the thinning horizon now
    uint64_t compactions = 0;
    uint64_t thinned = 0;              // items removed by thinning
    uint64_t refused = 0;              // frames a recording does not store, or that break the protocol
    uint64_t dropped_limit = 0;        // frames over the hard limit
    uint64_t dropped_channels = 0;     // frames of a new entity part past 65,535 channels
    uint64_t dropped_budget = 0;       // snapshots and scene updates refused once the budget is spent
    std::vector<std::string> status;   // what the recorder did about its budget, and errors, once each
};

enum class RecorderError {
    kNone,
    kBadPath,      // the path does not end with .mcap
    kExists,       // the path exists
    kLocked,       // another writer holds the recording's lock
    kIo,
    kFrame,        // a frame that a recording does not store, or that breaks the protocol
    kLimit,        // the hard limit, or 65,535 channels
    kClosed,
};

class Recorder {
public:
    // Creates the recording at options.path.
    static std::unique_ptr<Recorder> create(const RecorderOptions& options, std::string* err,
                                            RecorderError* code = nullptr);
    ~Recorder();

    // Records one frame received at receive_unix_ns.
    bool record(const uint8_t* frame, size_t n, int64_t receive_unix_ns, std::string* err,
                RecorderError* code = nullptr);
    // A commit when the cadence asks for one; the owner calls it from time to
    // time as well as after frames.
    bool tick(std::string* err);
    // A commit point now.
    bool commit(std::string* err);
    // Commits, writes each open segment's final index, summary and footer, and
    // releases the lock. Idempotent.
    bool close(std::string* err);

    // Compaction beside the writer (CompactionMode::kExternal). plan_compaction()
    // takes the budget's next step: true with a rewrite to run, false when the
    // recording is within its budget or the step needed no rewrite.
    // run_compaction() does the file work without the recorder's lock: it reads
    // the closed segment and writes and syncs its replacement beside it.
    // finish_compaction() renames it over the segment, syncs the folder and
    // replaces the manifest. A closed segment is never written by the writer, so
    // the three may interleave with record(), commit() and the roll-over.
    bool plan_compaction(CompactionJob* job);
    static bool run_compaction(CompactionJob* job, std::string* err);
    bool finish_compaction(CompactionJob* job, std::string* err);
    // Whether the recording is at its budget (a folder past its budget).
    bool over_budget() const;

    // For tests: stops as a killed process would, writing nothing more and
    // releasing the lock, so that the recording is left for recovery.
    void crash_for_tests();

    bool closed() const;
    const std::string& path() const { return opt_.path; }
    const std::string& uid() const { return uid_; }
    bool is_folder() const { return folder_; }
    RecorderStats stats() const;
    const SyncCounter& sync_counter() const { return syncs_; }
    // The lock that record(), tick(), commit(), close() and the compaction phases take.
    std::recursive_mutex& mutex() const { return mu_; }

private:
    Recorder() = default;
    bool start(std::string* err, RecorderError* code);
    int64_t now() const;
    uint16_t schema_for(const std::string& kind);
    // The channel of a frame; 0 when no channel can be made.
    uint16_t channel_for(const FrameInfo& info, std::string* err);
    uint16_t make_channel(ChannelDef def);
    std::string segment_path(uint32_t n) const;
    mcap::Metadata segment_metadata(uint32_t n, uint64_t first_item) const;
    bool open_segment(uint32_t n, std::string* err, RecorderError* code);
    SegmentIndex final_index() const;
    bool finish_segment(const mcap::Metadata* segment_end, std::string* err);
    bool roll_over(std::string* err);
    uint64_t segment_limit() const;
    bool write_manifest(std::string* err);
    // The budget's steps inline: at most one segment rewritten per call (design/recordings.md,
    // "When the budget is reached").
    bool enforce_budget(std::string* err);
    SegmentOptions writer_template() const;
    void note(const std::string& line);

    mutable std::recursive_mutex mu_;
    RecorderOptions opt_;
    std::string uid_;
    int64_t started_ns_ = 0;
    bool closed_ = false;
    bool folder_ = false;
    File lock_;                          // LOCK in a folder recording
    SyncCounter syncs_;
    Manifest manifest_;

    std::vector<TimelineDecl> timelines_;
    bool session_has_timelines_ = false;
    bool have_time_ = false;
    int64_t newest_time_ = 0;
    caliper_net::Json views_ = caliper_net::Json::array();

    std::map<std::string, uint16_t> schema_ids_;
    std::vector<mcap::Schema> schemas_;
    std::vector<ChannelDef> channels_;           // index = id - 1
    std::vector<mcap::Channel> mcap_channels_;
    std::map<std::tuple<std::string, std::string, std::string, std::string>, uint16_t> channel_keys_;
    std::vector<uint32_t> ordinals_;             // the next ordinal per channel
    uint64_t next_item_ = 0;
    IndexBuilder builder_;

    // The open segment and its index.
    std::unique_ptr<SegmentWriter> seg_;
    uint32_t seg_no_ = 0;
    uint64_t seg_first_item_ = 0;
    uint64_t closed_bytes_ = 0;                  // bytes of closed segments
    uint64_t written_ = 0;                       // bytes written to segments that are closed or rewritten
    SegmentIndex seg_index_;                     // what the segment holds so far (final when it closes)
    SegmentIndex delta_;                         // what the next delta adds
    uint32_t delta_first_chunk_ = 0;
    std::set<uint16_t> listed_channels_;         // channel definitions this segment's deltas listed
    size_t listed_entities_ = 0;                 // entities this segment's deltas listed (a prefix)
    bool dirty_ = false;                         // items since the last commit
    int64_t last_commit_ns_ = 0;

    uint32_t horizon_ = 1024;
    bool snapshots_stopped_ = false;
    uint32_t sweep_next_ = 0;                    // the next closed segment the current sweep compacts
    RecorderStats stats_;
    std::set<std::string> noted_;
};

}  // namespace caliper_rec
