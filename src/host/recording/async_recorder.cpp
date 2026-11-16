#include "recording/async_recorder.h"

#include "recording/frame_info.h"

#include <chrono>

namespace caliper_rec {

namespace {

constexpr uint64_t kReserveItemMax = 64ull << 10;

const char* kind_label(ItemKind k) {
    switch (k) {
        case ItemKind::kViews: return "views";
        case ItemKind::kControls: return "controls";
        case ItemKind::kSnapshot: return "snapshot";
        case ItemKind::kSeries: return "series";
        case ItemKind::kText: return "text";
        case ItemKind::kSceneUpdate: return "scene update";
        case ItemKind::kSceneTransforms: return "scene transforms";
        case ItemKind::kSceneClear: return "scene clear";
        case ItemKind::kSceneClasses: return "scene classes";
    }
    return "?";
}

}  // namespace

std::unique_ptr<AsyncRecorder> AsyncRecorder::start(const RecorderOptions& options, const AsyncOptions& async,
                                                    std::string* err, RecorderError* code) {
    RecorderOptions o = options;
    o.compaction = async.compaction_thread ? CompactionMode::kExternal : CompactionMode::kInline;
    std::unique_ptr<Recorder> rec = Recorder::create(o, err, code);
    if (!rec) return nullptr;
    std::unique_ptr<AsyncRecorder> a(new AsyncRecorder());
    a->rec_ = std::move(rec);
    a->opt_ = async;
    if (a->opt_.tick_ns <= 0) a->opt_.tick_ns = 100000000;
    a->reserve_cap_ = async.reserve_bytes ? async.reserve_bytes : async.queue_bytes / 64;
    a->writer_ = std::thread([p = a.get()] { p->writer_loop(); });
    if (async.compaction_thread) a->compactor_ = std::thread([p = a.get()] { p->compaction_loop(); });
    return a;
}

AsyncRecorder::~AsyncRecorder() { stop(nullptr); }

void AsyncRecorder::enqueue(Item item) {
    item.id = next_id_++;
    if (!item.key.empty()) pending_[item.key] = item.id;
    if (item.reserve)
        reserve_used_ += item.bytes.size();
    queued_bytes_ += item.bytes.size();
    if (queued_bytes_ > stats_.max_queued_bytes) stats_.max_queued_bytes = queued_bytes_;
    queue_.push_back(std::move(item));
    work_cv_.notify_one();
}

PushResult AsyncRecorder::push(const uint8_t* frame, size_t n, int64_t receive_unix_ns) {
    return push(std::vector<uint8_t>(frame, frame + n), receive_unix_ns);
}

PushResult AsyncRecorder::push(std::vector<uint8_t> frame, int64_t receive_unix_ns) {
    // Described outside the lock: the producer's only work beyond the copy it made.
    FrameInfo info;
    std::string why;
    const bool ok = describe_frame(frame.data(), frame.size(), &info, &why);
    std::lock_guard<std::mutex> lock(mu_);
    if (stopping_ || failed_ || stopped_) {
        ++stats_.stopped;
        return PushResult::kStopped;
    }
    if (!ok) {
        ++stats_.refused;
        return PushResult::kRefused;
    }
    ++stats_.pushed;
    const uint64_t n = frame.size();
    const bool is_static = (info.flags & kFlagStatic) != 0;
    Item item;
    item.kind = Kind::kFrame;
    item.receive_ns = receive_unix_ns;
    if (info.item == ItemKind::kSnapshot)
        item.key = "s|" + info.view + (is_static ? "|static" : "");
    else if (info.item == ItemKind::kSceneUpdate)
        item.key = "u|" + info.view + "|" + info.path + "|" + info.part + (is_static ? "|static" : "");
    const bool reserve_kind = info.item == ItemKind::kViews || info.item == ItemKind::kControls ||
                              info.item == ItemKind::kSceneClear || info.item == ItemKind::kSceneClasses ||
                              info.item == ItemKind::kSceneTransforms;
    const uint64_t normal = queued_bytes_ - reserve_used_;
    if (normal + n <= opt_.queue_bytes) {
        item.bytes = std::move(frame);
        enqueue(std::move(item));
        ++stats_.queued;
        return PushResult::kQueued;
    }
    if (reserve_kind && n <= kReserveItemMax && reserve_used_ + n <= reserve_cap_) {
        item.reserve = true;
        item.bytes = std::move(frame);
        enqueue(std::move(item));
        ++stats_.queued;
        return PushResult::kQueued;
    }
    if (!item.key.empty()) {
        auto it = pending_.find(item.key);
        if (it != pending_.end()) {
            Item& old = queue_[(size_t)(it->second - front_id_)];
            if (normal - old.bytes.size() + n <= opt_.queue_bytes) {
                queued_bytes_ = queued_bytes_ - old.bytes.size() + n;
                old.bytes = std::move(frame);
                old.receive_ns = receive_unix_ns;
                if (queued_bytes_ > stats_.max_queued_bytes) stats_.max_queued_bytes = queued_bytes_;
                ++stats_.replaced;
                return PushResult::kReplaced;
            }
        }
    }
    ++stats_.dropped;
    stats_.dropped_bytes += n;
    ++stats_.dropped_by_kind[kind_label(info.item)];
    return PushResult::kDropped;
}

void AsyncRecorder::request_commit() {
    std::lock_guard<std::mutex> lock(mu_);
    if (stopping_ || failed_ || stopped_) return;
    Item item;
    item.kind = Kind::kCommit;
    enqueue(std::move(item));
}

bool AsyncRecorder::flush(std::string* err) {
    std::unique_lock<std::mutex> lock(mu_);
    if (stopping_ || failed_ || stopped_) {
        if (err) *err = failed_ ? error_ : "caliper: the recorder is stopped";
        return false;
    }
    Item item;
    item.kind = Kind::kFlush;
    enqueue(std::move(item));
    const uint64_t id = next_id_ - 1;
    done_cv_.wait(lock, [&] { return flushes_done_ >= id || failed_ || writer_done_; });
    if (flushes_done_ >= id) return true;
    if (err) *err = failed_ ? error_ : "caliper: the recorder stopped";
    return false;
}

void AsyncRecorder::wake_compaction() {
    if (!opt_.compaction_thread || !rec_->over_budget()) return;
    std::lock_guard<std::mutex> lock(cmu_);
    cwake_ = true;
    ccv_.notify_one();
}

void AsyncRecorder::writer_loop() {
    for (;;) {
        Item it;
        bool have = false;
        {
            std::unique_lock<std::mutex> lock(mu_);
            work_cv_.wait_for(lock, std::chrono::nanoseconds(opt_.tick_ns),
                              [&] { return stopping_ || (!paused_ && !queue_.empty()); });
            if (!queue_.empty() && (!paused_ || stopping_)) {
                it = std::move(queue_.front());
                queue_.pop_front();
                front_id_ = it.id + 1;
                queued_bytes_ -= it.bytes.size();
                if (it.reserve) reserve_used_ -= it.bytes.size();
                if (!it.key.empty()) {
                    auto p = pending_.find(it.key);
                    if (p != pending_.end() && p->second == it.id) pending_.erase(p);
                }
                have = true;
            } else if (stopping_) {
                break;
            }
            if (failed_) {
                if (it.kind == Kind::kFlush) done_cv_.notify_all();
                continue;   // after a failure, what remains is dropped
            }
        }
        std::string err;
        RecorderError code = RecorderError::kNone;
        bool ok = true;
        if (!have) {
            ok = rec_->tick(&err);
        } else if (it.kind == Kind::kFrame) {
            // Frames the recorder refuses (kFrame, kLimit) are counted in its stats; only a
            // failed write stops the writer.
            if (!rec_->record(it.bytes.data(), it.bytes.size(), it.receive_ns, &err, &code))
                ok = code != RecorderError::kIo && code != RecorderError::kClosed;
            std::lock_guard<std::mutex> lock(mu_);
            ++stats_.recorded;
        } else {
            ok = rec_->commit(&err);
        }
        if (ok) wake_compaction();
        std::lock_guard<std::mutex> lock(mu_);
        if (!ok && !failed_) {
            failed_ = true;
            error_ = err;
            queue_.clear();
            pending_.clear();
            queued_bytes_ = reserve_used_ = 0;
        }
        if (have && it.kind == Kind::kFlush) flushes_done_ = it.id;
        done_cv_.notify_all();
    }
    std::lock_guard<std::mutex> lock(mu_);
    writer_done_ = true;
    done_cv_.notify_all();
}

void AsyncRecorder::compaction_loop() {
    for (;;) {
        {
            std::unique_lock<std::mutex> lock(cmu_);
            ccv_.wait(lock, [&] { return cstop_ || cwake_; });
            if (cstop_) break;
            cwake_ = false;
            cbusy_ = true;
        }
        // Rewrites one segment after another while the recording is past its budget;
        // a stop is honoured between two rewrites.
        for (int k = 0; k < 1000000; ++k) {
            {
                std::lock_guard<std::mutex> lock(cmu_);
                if (cstop_) break;
            }
            CompactionJob job;
            if (!rec_->plan_compaction(&job)) break;
            std::string err;
            if (!Recorder::run_compaction(&job, &err) || !rec_->finish_compaction(&job, &err)) {
                std::lock_guard<std::mutex> lock(mu_);
                if (error_.empty()) error_ = err;
                break;
            }
        }
        std::lock_guard<std::mutex> lock(cmu_);
        cbusy_ = false;
        cidle_cv_.notify_all();
    }
    std::lock_guard<std::mutex> lock(cmu_);
    cbusy_ = false;
    cidle_cv_.notify_all();
}

bool AsyncRecorder::wait_compaction_idle(int64_t timeout_ns) {
    if (!opt_.compaction_thread) return true;
    std::unique_lock<std::mutex> lock(cmu_);
    return cidle_cv_.wait_for(lock, std::chrono::nanoseconds(timeout_ns), [&] { return !cbusy_ && !cwake_; });
}

bool AsyncRecorder::stop(std::string* err) {
    std::lock_guard<std::mutex> once(stop_mu_);
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (stopped_) return !failed_;
        stopping_ = true;
        paused_ = false;
        work_cv_.notify_all();
    }
    if (writer_.joinable()) writer_.join();
    {
        std::lock_guard<std::mutex> lock(cmu_);
        cstop_ = true;
        ccv_.notify_all();
    }
    if (compactor_.joinable()) compactor_.join();
    std::string why;
    const bool closed = rec_->close(&why);
    std::lock_guard<std::mutex> lock(mu_);
    stopped_ = true;
    if (!closed && !failed_) {
        failed_ = true;
        error_ = why;
    }
    if (failed_ && err) *err = error_;
    return !failed_;
}

bool AsyncRecorder::stopped() const {
    std::lock_guard<std::mutex> lock(mu_);
    return stopped_;
}

std::string AsyncRecorder::error() const {
    std::lock_guard<std::mutex> lock(mu_);
    return error_;
}

QueueStats AsyncRecorder::queue_stats() const {
    std::lock_guard<std::mutex> lock(mu_);
    QueueStats s = stats_;
    s.queued_bytes = queued_bytes_;
    s.queued_items = queue_.size();
    return s;
}

void AsyncRecorder::pause_writer_for_tests(bool paused) {
    std::lock_guard<std::mutex> lock(mu_);
    paused_ = paused;
    work_cv_.notify_all();
}

}  // namespace caliper_rec
