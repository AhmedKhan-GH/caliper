#include "job_system.h"
#include "crash_guard.h"
#include <algorithm>
#include <atomic>
#include <cinttypes>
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
};

JobSystem::JobSystem() : JobSystem(std::chrono::steady_clock::now) {}
JobSystem::JobSystem(ShutdownClock now) : shutdown_now_(std::move(now)) {}
JobSystem::~JobSystem() { cancel_all_and_join(); }

namespace {
bool ctl_cancelled(const CaliperJobControl* ctl) {
    return reinterpret_cast<const ControlBlock*>(ctl)->cancelled.load();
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
    std::lock_guard<std::mutex> lk(mutex_);
    if (stopped_) return {0, "The job system is closed."};
    reap_finished_locked();
    auto job = std::make_unique<Job>();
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
        raw->running.store(false);
    };
    try {
        raw->thread = std::thread(std::move(perform));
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
    if (Job* j = find(id)) return j->running.load();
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
    view.running = job.running.load();
    view.failed = job.failed.load();
    view.label = bounded_text(job.label);
    view.progress = job.block.progress.load();
    {
        std::lock_guard<std::mutex> lk(job.block.msg_mutex);
        view.message = bounded_text(job.block.message);
    }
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
    std::lock_guard<std::mutex> lk(mutex_);
    // The panel calls this every frame: the natural place to reap. The const
    // is about the job list, not the thread handles.
    const_cast<JobSystem*>(this)->reap_finished_locked();
    std::vector<JobView> out;
    out.reserve(jobs_.size() + remote_jobs_.size());
    for (const auto& job : jobs_) out.push_back(view_of(*job));
    for (const auto& entry : remote_jobs_) out.push_back(entry.second.view);
    std::sort(out.begin(), out.end(), [](const JobView& a, const JobView& b) {
        if (a.running != b.running) return a.running;
        return a.running ? a.id > b.id : a.id < b.id;
    });
    return out;
}

int JobSystem::reap_finished_locked() {
    // running==false is the worker's last store, so these joins only wait for
    // the thread to fall off the end of its lambda — instant.
    int n = 0;
    for (auto& j : jobs_)
        if (!j->running.load() && j->thread.joinable()) {
            j->thread.join();
            n++;
        }
    return n;
}

int JobSystem::reap_finished() {
    std::lock_guard<std::mutex> lk(mutex_);
    return reap_finished_locked();
}

void JobSystem::clear_finished() {
    std::vector<std::unique_ptr<Job>> done;
    {
        std::lock_guard<std::mutex> lk(mutex_);
        auto remote = remote_jobs_.begin();
        while (remote != remote_jobs_.end()) {
            if (remote->second.view.running) ++remote;
            else remote = remote_jobs_.erase(remote);
        }
        auto it = jobs_.begin();
        while (it != jobs_.end()) {
            if (!(*it)->running.load()) {
                done.push_back(std::move(*it));
                it = jobs_.erase(it);
            } else ++it;
        }
    }
    // Join outside the lock: the fn has already returned (running==false),
    // so these joins are instant (usually already reaped) — but join we must
    // before ~Job.
    for (auto& j : done)
        if (j->thread.joinable()) j->thread.join();
}

bool JobSystem::cancel_all_and_join(std::chrono::milliseconds deadline, bool keep_finished) {
    std::vector<std::unique_ptr<Job>> taken;
    {
        std::lock_guard<std::mutex> lk(mutex_);
        if (keep_finished) stopped_ = true;
        for (auto& j : jobs_) j->block.cancelled.store(true);
        for (auto& entry : remote_jobs_)
            if (entry.second.view.running) entry.second.cancel_requested = true;
        taken.swap(jobs_);
    }
    // Poll the running flags, joining each worker the moment it exits. A
    // worker that honors cancel is joined for real (its post-cancel cleanup
    // finishes before we return); one that ignores it only costs us the
    // deadline.
    const auto until = shutdown_now_() + deadline;
    for (;;) {
        bool any_running = false;
        for (auto& j : taken) {
            if (!j) continue;
            if (j->running.load()) { any_running = true; continue; }
            if (j->thread.joinable()) j->thread.join();
            if (!keep_finished) j.reset();
        }
        if (!any_running) break;
        if (shutdown_now_() >= until) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    // Stragglers: say which, detach, and LEAK their Job on purpose. The
    // detached worker keeps reading its ControlBlock through ctl; destroying
    // the Job here would be a use-after-free on a thread we no longer control.
    // The leak is bounded by the process lifetime, which is where we are.
    int n = 0;
    std::string names;
    for (auto& j : taken) {
        if (!j || !j->thread.joinable()) continue;
        if (!j->running.load()) {
            j->thread.join();
            continue;
        }
        if (n++) names += ", ";
        names += "\"" + j->label + "\" (#" + std::to_string(j->id) + ")";
        j->thread.detach();
        (void)j.release();
    }
    if (n)
        std::fprintf(stderr,
                     "[jobs] %d job(s) still running %lld ms after cancel; "
                     "detaching: %s\n",
                     n, static_cast<long long>(deadline.count()), names.c_str());
    if (keep_finished) {
        taken.erase(std::remove(taken.begin(), taken.end(), nullptr), taken.end());
        std::lock_guard<std::mutex> lk(mutex_);
        jobs_.swap(taken);
    }
    return n == 0;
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
