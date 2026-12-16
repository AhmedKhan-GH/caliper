#include "job_system.h"
#include "crash_guard.h"
#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <chrono>
#include <future>
#include <cstdio>
#include <exception>
#include <system_error>

namespace caliper_host {

void JobOwner::record_fault(const std::string& label, const std::string& fault) {
    std::lock_guard<std::mutex> lk(mu_);
    if (faulted_.load(std::memory_order_relaxed)) return;
    fault_ = "background job \"" + label + "\": " + fault;
    faulted_.store(true, std::memory_order_release);   // text first, then flag
}

std::string JobOwner::fault() const {
    std::lock_guard<std::mutex> lk(mu_);
    return fault_;
}

namespace {
thread_local const std::shared_ptr<JobOwner>* t_owner = nullptr;
constexpr std::size_t kRemoteJobEntries = 256;
constexpr char kPressureStopped[] = "refused: stopped due to critical system memory pressure";
} // namespace

JobOwnerScope::JobOwnerScope(const std::shared_ptr<JobOwner>& owner)
    : prev_(t_owner) {
    t_owner = &owner;
}
JobOwnerScope::~JobOwnerScope() { t_owner = prev_; }

std::shared_ptr<JobOwner> JobOwnerScope::current() {
    return t_owner ? *t_owner : nullptr;
}

// The C control block handed to job fns. ctl is the FIRST member of a
// standard-layout struct, so the thunks recover the block from the ctl
// pointer with a cast — the same first-member idiom the fixture host uses.
struct ControlBlock {
    CaliperJobControl ctl{};
    std::atomic<bool> cancelled{false};
    mutable std::atomic<bool> cancel_observed{false};
    std::atomic<bool> pressure_stopped{false};
    std::atomic<float> progress{0.0f};
    mutable std::mutex msg_mutex;
    std::string message;
};
static_assert(offsetof(ControlBlock, ctl) == 0);

struct JobSystem::Job {
    uint64_t id = 0;
    std::string label;
    ControlBlock block;
    std::atomic<bool> running{true};
    std::atomic<bool> failed{false};
    std::function<void(const CaliperJobControl*)> fn;
    std::thread thread;
    bool started = false;
    std::promise<void> exited;
    std::future<void> completion = exited.get_future();

    bool finished() const {
        return !running.load() &&
               (!started || completion.wait_for(std::chrono::seconds{0}) == std::future_status::ready);
    }
};

JobSystem::JobSystem() = default;
JobSystem::~JobSystem() { cancel_all_and_join(); }

namespace {
bool ctl_cancelled(const CaliperJobControl* ctl) {
    const auto* block = reinterpret_cast<const ControlBlock*>(ctl);
    const bool cancelled = block->cancelled.load();
    if (cancelled) block->cancel_observed.store(true);
    return cancelled;
}
void ctl_progress(const CaliperJobControl* ctl, float frac, const char* msg) {
    auto* b = const_cast<ControlBlock*>(
        reinterpret_cast<const ControlBlock*>(ctl));
    if (frac < 0.0f) frac = 0.0f;
    if (frac > 1.0f) frac = 1.0f;
    b->progress.store(frac);
    if (msg) {
        // Copy the instrument's string BEFORE taking the lock: a bad msg faults
        // in this copy, and in a guarded job the guard then siglongjmps out —
        // with msg_mutex held, the job's own failure report and the panel's
        // views() would both block on it forever.
        std::string text(msg);
        std::lock_guard<std::mutex> lk(b->msg_mutex);
        if (!b->pressure_stopped.load(std::memory_order_acquire))
            b->message = std::move(text);
    }
}
} // namespace

uint64_t JobSystem::submit(std::string label, CaliperJobFn fn, void* user) {
    if (!fn) return 0;
    return start(std::move(label), [fn, user](const CaliperJobControl* ctl) { fn(user, ctl); },
                 /*guarded=*/false, nullptr).id;
}

JobSystem::Submission JobSystem::submit(std::string label, std::function<void()> fn) {
    if (!fn) return {0, "The job has no function."};
    return start(std::move(label), [fn = std::move(fn)](const CaliperJobControl*) { fn(); },
                 /*guarded=*/false, nullptr);
}

uint64_t JobSystem::submit_guarded(std::string label, CaliperJobFn fn,
                                   void* user) {
    if (!fn) return 0;
    return start(std::move(label), [fn, user](const CaliperJobControl* ctl) { fn(user, ctl); },
                 /*guarded=*/true, JobOwnerScope::current()).id;
}

JobSystem::Submission JobSystem::start(std::string label, std::function<void(const CaliperJobControl*)> fn,
                                      bool guarded, std::shared_ptr<JobOwner> owner) {
    reap_finished();
    std::lock_guard<std::mutex> lk(mutex_);
    if (stopped_) return {0, "The job system is closed."};
    auto job = std::make_shared<Job>();
    job->id = next_id_++;
    job->label = std::move(label);
    job->block.ctl.struct_size = sizeof(CaliperJobControl);
    job->block.ctl.cancelled = &ctl_cancelled;
    job->block.ctl.progress = &ctl_progress;
    Job* raw = job.get();
    jobs_.push_back(std::move(job));
    auto refuse = [raw](const char* status, const char* reason) {
        raw->block.message = status;
        raw->failed.store(true);
        raw->running.store(false);
        std::fprintf(stderr, "[jobs] job #%" PRIu64 " \"%s\" %s\n",
                     raw->id, raw->label.c_str(), status);
        return Submission{raw->id, reason};
    };
    if (critical_pressure_.load(std::memory_order_acquire) ||
        current_memory_pressure_level() == MemoryPressureLevel::kCritical) {
        return refuse("refused: critical system memory pressure",
                      "The job was refused due to critical system memory pressure.");
    }
    raw->fn = std::move(fn);
    auto perform = [raw, guarded, owner = std::move(owner)] {
        raw->exited.set_value_at_thread_exit();
        auto callback = std::move(raw->fn);
        // A fn that threw or faulted: flag it, put the reason where the Jobs
        // panel already looks (the message), and say so once on stderr.
        auto fail = [raw](const char* what) {
            {
                std::lock_guard<std::mutex> lk(raw->block.msg_mutex);
                raw->block.message = std::string("failed: ") + what;
            }
            raw->failed.store(true);
            std::fprintf(stderr, "[jobs] job #%" PRIu64 " \"%s\" failed: %s\n",
                         raw->id, raw->label.c_str(), what);
        };
        if (guarded) {
            // Instrument code (caliper.jobs.v1): under the crash guard, so a
            // fault fails this job instead of the host. No host lock is held
            // across fn — mutex_ is only ever the submitter's, never this
            // thread's, and the ctl thunks copy instrument memory before
            // taking msg_mutex — so the guard's siglongjmp out of fn strands
            // no lock. Jobs this fn submits inherit its owner.
            JobOwnerScope scope(owner);
            const GuardResult r =
                guarded_call([&] { callback(&raw->block.ctl); });
            if (!r.ok) {
                fail(r.fault.c_str());
                if (owner) owner->record_fault(raw->label, r.fault);
            }
        } else {
            // Trusted host code, not signal-guarded (§15) — but an exception
            // escaping a std::thread is std::terminate for the whole host, so
            // that much is contained here: the job fails, the host lives.
            try {
                callback(&raw->block.ctl);
            } catch (const std::exception& e) {
                fail(e.what());
            } catch (...) {
                fail("non-std exception");
            }
        }
        if (raw->block.pressure_stopped.load(std::memory_order_acquire)) {
            {
                std::lock_guard<std::mutex> lk(raw->block.msg_mutex);
                raw->block.message = kPressureStopped;
            }
            raw->failed.store(true);
        }
        callback = nullptr;
        if (raw->block.cancel_observed.load() && !raw->failed.load() &&
            raw->block.progress.load() < 1.0f) {
            std::lock_guard<std::mutex> lk(raw->block.msg_mutex);
            raw->block.message = "Stopped.";
        }
        raw->running.store(false);
    };
    try {
        raw->thread = std::thread(std::move(perform));
        raw->started = true;
    } catch (const std::system_error&) {
        // Release the refused function after the scheduler mutex is released.
        fn = std::move(raw->fn);
        return refuse("refused: worker thread unavailable", "The job could not start a worker thread.");
    }
    return {raw->id, {}};
}

JobSystem::Job* JobSystem::find(uint64_t id) const {
    const auto it = std::lower_bound(jobs_.begin(), jobs_.end(), id,
        [](const auto& job, uint64_t key) { return job->id < key; });
    return it != jobs_.end() && (*it)->id == id ? it->get() : nullptr;
}

void JobSystem::request_cancel(uint64_t id) {
    std::lock_guard<std::mutex> lk(mutex_);
    if (Job* j = find(id)) j->block.cancelled.store(true);
    const auto remote = remote_jobs_.find(id);
    if (remote != remote_jobs_.end() && remote->second.view.running)
        remote->second.cancel_requested = true;
}

bool JobSystem::is_running(uint64_t id) const {
    std::lock_guard<std::mutex> lk(mutex_);
    if (Job* j = find(id)) return !j->finished();
    const auto remote = remote_jobs_.find(id);
    return remote != remote_jobs_.end() && remote->second.view.running;
}

bool JobSystem::failed(uint64_t id) const {
    std::lock_guard<std::mutex> lk(mutex_);
    if (Job* j = find(id)) return j->failed.load();
    const auto remote = remote_jobs_.find(id);
    return remote != remote_jobs_.end() && remote->second.view.failed;
}

float JobSystem::progress_of(uint64_t id) const {
    std::lock_guard<std::mutex> lk(mutex_);
    if (Job* j = find(id)) return j->block.progress.load();
    const auto remote = remote_jobs_.find(id);
    return remote != remote_jobs_.end() ? remote->second.view.progress : 0.0f;
}

JobSystem::JobView JobSystem::view_of(const Job& job, std::size_t text_bytes) {
    auto bounded_text = [text_bytes](const std::string& text) {
        auto end = std::min(text.size(), text_bytes);
        // If the cut lands inside a UTF-8 character, omit that character.
        while (end < text.size() && end > 0 && (text[end] & 0xc0) == 0x80) --end;
        return text.substr(0, end);
    };
    JobView view;
    view.id = job.id;
    // Read running first. A terminal view must include the worker's last
    // progress and message, because the child sends that view only once.
    view.running = !job.finished();
    view.failed = job.failed.load();
    view.label = bounded_text(job.label);
    view.progress = job.block.progress.load();
    {
        std::lock_guard<std::mutex> lk(job.block.msg_mutex);
        view.message = bounded_text(job.block.message);
    }
    if (view.running && job.block.cancelled.load() && !view.failed)
        view.message = bounded_text("Stop requested.");
    return view;
}

std::optional<JobSystem::JobView> JobSystem::next_local_view(uint64_t after,
                                                            std::size_t text_bytes) const {
    std::lock_guard<std::mutex> lk(mutex_);
    const auto it = std::upper_bound(jobs_.begin(), jobs_.end(), after,
        [](uint64_t key, const auto& job) { return key < job->id; });
    if (it == jobs_.end()) return std::nullopt;
    return view_of(**it, text_bytes);
}

uint64_t JobSystem::add_remote_view(JobView view) {
    std::lock_guard<std::mutex> lk(mutex_);
    if (remote_jobs_.size() >= kRemoteJobEntries) {
        // IDs are ordered by submission. Preserve every live cancellation target.
        const auto finished = std::find_if(remote_jobs_.begin(), remote_jobs_.end(),
            [](const auto& entry) { return !entry.second.view.running; });
        if (finished == remote_jobs_.end()) return 0;
        remote_jobs_.erase(finished);
    }
    const uint64_t id = next_id_++;
    view.id = id;
    RemoteJob remote{std::move(view)};
    remote.cancel_requested = stopped_ && remote.view.running;
    if (remote.view.running && critical_pressure_.load(std::memory_order_acquire)) {
        remote.view.failed = true;
        remote.view.message = kPressureStopped;
        remote.cancel_requested = remote.pressure_stopped = true;
    }
    remote_jobs_.emplace(id, std::move(remote));
    return id;
}

bool JobSystem::update_remote_view(uint64_t id, JobView view) {
    std::lock_guard<std::mutex> lk(mutex_);
    const auto it = remote_jobs_.find(id);
    if (it == remote_jobs_.end() || !it->second.view.running) return false;
    auto& remote = it->second;
    view.id = id;
    if (remote.pressure_stopped) {
        view.failed = true;
        view.message = kPressureStopped;
    }
    remote.view = std::move(view);
    return remote.view.running && remote.cancel_requested;
}

void JobSystem::disconnect_remote_view(uint64_t id) {
    std::lock_guard<std::mutex> lk(mutex_);
    const auto it = remote_jobs_.find(id);
    if (it == remote_jobs_.end() || !it->second.view.running) return;
    auto& view = it->second.view;
    view.message = "failed: instrument process disconnected";
    view.failed = true;
    view.running = false;
}

std::vector<JobSystem::JobView> JobSystem::views() const {
    // Reap outside mutex_: thread exit can release objects that call services.
    const_cast<JobSystem*>(this)->reap_finished();
    std::lock_guard<std::mutex> lk(mutex_);
    std::vector<JobView> out;
    out.reserve(jobs_.size() + remote_jobs_.size());
    for (const auto& job : jobs_) out.push_back(view_of(*job));
    for (const auto& entry : remote_jobs_) {
        auto view = entry.second.view;
        if (view.running && entry.second.cancel_requested && !view.failed)
            view.message = "Stop requested.";
        out.push_back(std::move(view));
    }
    std::sort(out.begin(), out.end(), [](const JobView& a, const JobView& b) {
        if (a.running != b.running) return a.running;
        return a.running ? a.id > b.id : a.id < b.id;
    });
    return out;
}

int JobSystem::reap_finished() {
    struct Finished {
        std::shared_ptr<Job> job;
        std::thread thread;
    };
    std::vector<Finished> finished;
    {
        std::lock_guard<std::mutex> lk(mutex_);
        for (auto& job : jobs_) {
            if (!job->finished() || !job->thread.joinable()) continue;
            finished.push_back({job, std::move(job->thread)});
            ++joins_in_progress_;
        }
    }
    for (auto& entry : finished) entry.thread.join();
    {
        std::lock_guard<std::mutex> lk(mutex_);
        joins_in_progress_ -= finished.size();
        joined_.notify_all();
    }
    return static_cast<int>(finished.size());
}

void JobSystem::clear_finished() {
    reap_finished();
    std::vector<std::shared_ptr<Job>> done;
    {
        std::lock_guard<std::mutex> lk(mutex_);
        auto remote = remote_jobs_.begin();
        while (remote != remote_jobs_.end()) {
            if (remote->second.view.running) ++remote;
            else remote = remote_jobs_.erase(remote);
        }
        auto it = jobs_.begin();
        while (it != jobs_.end()) {
            if ((*it)->finished() && !(*it)->thread.joinable()) {
                done.push_back(std::move(*it));
                it = jobs_.erase(it);
            } else ++it;
        }
    }
    // Release functions and their captured state outside mutex_.
}

void JobSystem::request_cancel_all() {
    std::lock_guard<std::mutex> lk(mutex_);
    stopped_ = true;
    for (auto& job : jobs_) job->block.cancelled.store(true);
    for (auto& entry : remote_jobs_)
        if (entry.second.view.running) entry.second.cancel_requested = true;
}

bool JobSystem::has_running_jobs() const {
    std::lock_guard<std::mutex> lk(mutex_);
    if (joins_in_progress_) return true;
    for (const auto& job : jobs_)
        if (!job->finished()) return true;
    for (const auto& entry : remote_jobs_)
        if (entry.second.view.running) return true;
    return false;
}

bool JobSystem::cancel_all_and_join(bool keep_finished) {
    request_cancel_all();
    struct Joining {
        std::shared_ptr<Job> job;
        std::thread thread;
    };
    std::vector<Joining> joining;
    {
        std::lock_guard<std::mutex> lk(mutex_);
        for (auto& job : jobs_) {
            if (!job->thread.joinable()) continue;
            joining.push_back({job, std::move(job->thread)});
            ++joins_in_progress_;
        }
    }
    // Cancellation reaches all workers before any join. Keep each Job visible
    // and retain its control block, function and owner until thread exit.
    for (auto& entry : joining) entry.thread.join();
    std::vector<std::shared_ptr<Job>> finished;
    {
        std::unique_lock<std::mutex> lk(mutex_);
        joins_in_progress_ -= joining.size();
        joined_.notify_all();
        joined_.wait(lk, [this] { return joins_in_progress_ == 0; });
        if (!keep_finished) finished.swap(jobs_);
    }
    return true;
}

void JobSystem::resume_submissions() {
    std::lock_guard<std::mutex> lk(mutex_);
    stopped_ = false;
}

void JobSystem::on_memory_pressure(MemoryPressureLevel level) {
    if (level != MemoryPressureLevel::kCritical) {
        critical_pressure_.store(false, std::memory_order_release);
        return;
    }
    critical_pressure_.store(true, std::memory_order_release);
    std::lock_guard<std::mutex> lk(mutex_);
    for (auto& j : jobs_) {
        if (!j->running.load()) continue;
        j->block.pressure_stopped.store(true, std::memory_order_release);
        j->block.cancelled.store(true);
        {
            std::lock_guard<std::mutex> mk(j->block.msg_mutex);
            j->block.message = kPressureStopped;
        }
        j->failed.store(true);
        std::fprintf(stderr,
                     "[jobs] job #%" PRIu64 " \"%s\" refused: stopped due to critical system memory pressure\n",
                     j->id, j->label.c_str());
    }
    for (auto& entry : remote_jobs_) {
        auto& remote = entry.second;
        if (!remote.view.running) continue;
        remote.view.message = kPressureStopped;
        remote.view.failed = true;
        remote.cancel_requested = remote.pressure_stopped = true;
    }
}

} // namespace caliper_host
