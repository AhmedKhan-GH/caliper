#pragma once
// recovery.h: Caliper's repair of a segment whose writer died
// (design/recordings.md, "Recovery and the standard tools"), never `mcap recover`.
//
// The segment is cut at its last commit point whose chunks all pass their CRC:
// the end of the newest index delta that names exactly the chunks before it,
// so the repaired segment holds exactly what a tailing reader saw, all of each
// commit or none of it. Its index is the merged deltas up to that point,
// appended as the final index; the summary and the footer follow, and the file
// is synced once. No data record is rewritten, so alignment and mixed
// compression survive. A segment that ends before its first commit point (its
// caliper.segment metadata) cannot be repaired and is reported as such.
#include "recording/file_io.h"
#include "recording/segment_reader.h"

#include <cstdint>
#include <string>

namespace caliper_rec {

struct RecoveryResult {
    bool was_complete = false;   // the segment had its footer: nothing was done
    bool recovered = false;
    uint64_t cut_at = 0;         // where the segment was cut
    uint64_t bytes_before = 0, bytes_after = 0;
    uint64_t items = 0;          // the items it keeps
    std::string reason;          // what the scan found past the cut, when it stopped on damage
};

// Repairs the segment at `path`. With `lock_file`, first takes the writer's
// lock on the file itself, as for a single-file recording (kLocked while a
// writer holds it); the caller of a segment in a folder holds LOCK instead.
bool recover_segment(const std::string& path, bool lock_file, bool full_sync, SyncCounter* syncs,
                     RecoveryResult* out, std::string* err, ReadError* code = nullptr);

}  // namespace caliper_rec
