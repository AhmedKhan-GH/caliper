#pragma once
// async_recorder.h: the recorder on a thread of its own behind a bounded write
// queue, with compaction on a second thread beside it (design/recordings.md,
// "Recorders", "Budgets", "Guarantees"). This is the interface that Caliper
// LIB's caliper.record and the app's recorder call: start() a recording, push()
// each frame as the subscriber receives it, request_commit() or flush() at will,
// and stop() it.
//
// push() never waits for the writer: it describes the frame, takes the queue's
// lock for a moment and returns at once. The queue holds at most queue_bytes
// (64 MiB by default). When a frame does not fit:
//   - a snapshot of a view, or an update of an entity part, replaces the one of
//     the same view or part that waits in the queue, in its place, as for a slow
//     viewer (kReplaced);
//   - VIEWS, CONTROLS, scene clears, class tables and entity transforms of at
//     most 64 KiB go into a reserve beyond the queue, a 64th of its size, since
//     losing one would change what the recording shows of everything after it
//     (kQueued);
//   - anything else is dropped and counted by kind (kDropped): series values,
//     text lines, and a snapshot or update with nothing to replace.
// A frame that a recording does not store is refused before it is queued
// (kRefused); after stop() or a write error, pushes return kStopped.
//
// The writer thread records the frames in order, commits as the sync mode asks
// (tick() at least every tick_ns while idle) and wakes the compaction thread
// when the recording is past its budget. The compaction thread then rewrites
// closed segments one after another, each without the recorder's lock except to
// plan it and to replace the segment, so a writer that outpaces compaction never
// waits for it. stop() records what is queued, commits, lets a compaction in
// progress finish and starts no other, then closes the recording: its last
// commit point is its end.
#include "recording/recorder.h"

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace caliper_rec {

struct AsyncOptions {
    uint64_t queue_bytes = 64ull << 20;
    uint64_t reserve_bytes = 0;           // 0: queue_bytes / 64
    int64_t tick_ns = 100000000;          // the writer's longest wait between ticks
    bool compaction_thread = true;        // false: compaction inline at commit points
};

enum class PushResult { kQueued, kReplaced, kDropped, kRefused, kStopped };

struct QueueStats {
    uint64_t pushed = 0;                  // frames offered while running
    uint64_t queued = 0, replaced = 0, dropped = 0, refused = 0, stopped = 0;
    uint64_t dropped_bytes = 0;
    std::map<std::string, uint64_t> dropped_by_kind;   // series, text, snapshot, scene update, ...
    uint64_t queued_bytes = 0, max_queued_bytes = 0, queued_items = 0;
    uint64_t recorded = 0;                // frames the writer handed to the recorder
};

class AsyncRecorder {
public:
    static std::unique_ptr<AsyncRecorder> start(const RecorderOptions& options, const AsyncOptions& async,
                                                std::string* err, RecorderError* code = nullptr);
    ~AsyncRecorder();
    AsyncRecorder(const AsyncRecorder&) = delete;
    AsyncRecorder& operator=(const AsyncRecorder&) = delete;

    PushResult push(std::vector<uint8_t> frame, int64_t receive_unix_ns);
    PushResult push(const uint8_t* frame, size_t n, int64_t receive_unix_ns);
    // A commit point after everything pushed before it.
    void request_commit();
    // Waits until everything pushed before it is recorded and committed. False
    // when the writer failed or the recorder stopped before.
    bool flush(std::string* err);
    // Waits until the compaction thread has nothing to do (the recording is within
    // its budget, or the budget's steps are spent), at most timeout_ns.
    bool wait_compaction_idle(int64_t timeout_ns);
    // Records what is queued, commits, finishes a compaction in progress and closes. Idempotent.
    bool stop(std::string* err);

    bool stopped() const;
    // The writer thread's first error (a write that failed, as on a full disk), or "".
    std::string error() const;
    QueueStats queue_stats() const;
    RecorderStats recorder_stats() const { return rec_->stats(); }
    const std::string& path() const { return rec_->path(); }
    bool is_folder() const { return rec_->is_folder(); }
    // For tests: while paused the writer takes nothing from the queue.
    void pause_writer_for_tests(bool paused);

private:
    AsyncRecorder() = default;
    enum class Kind : uint8_t { kFrame, kCommit, kFlush };
    struct Item {
        Kind kind = Kind::kFrame;
        uint64_t id = 0;
        std::vector<uint8_t> bytes;
        int64_t receive_ns = 0;
        std::string key;                  // the coalescing key, "" when it does not coalesce
        bool reserve = false;             // counts against the reserve
    };
    void writer_loop();
    void compaction_loop();
    void enqueue(Item item);              // under mu_
    void wake_compaction();

    std::unique_ptr<Recorder> rec_;
    AsyncOptions opt_;
    uint64_t reserve_cap_ = 0;

    mutable std::mutex mu_;
    std::condition_variable work_cv_, done_cv_;
    std::deque<Item> queue_;
    uint64_t next_id_ = 1, front_id_ = 1;
    std::unordered_map<std::string, uint64_t> pending_;   // coalescing key -> id of its item in the queue
    uint64_t queued_bytes_ = 0, reserve_used_ = 0;
    uint64_t flushes_done_ = 0, flushes_asked_ = 0;
    bool stopping_ = false, writer_done_ = false, failed_ = false, paused_ = false, stopped_ = false;
    std::string error_;
    QueueStats stats_;

    std::mutex cmu_;
    std::condition_variable ccv_, cidle_cv_;
    bool cstop_ = false, cwake_ = false, cbusy_ = false;

    std::thread writer_, compactor_;
    std::mutex stop_mu_;
};

}  // namespace caliper_rec
