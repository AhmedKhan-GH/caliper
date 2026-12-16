#pragma once
#include "memory_pressure.h"
#include <caliper/services/jobs_v1.h>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace caliper_host {

// The instrument a guarded job runs for (submit_guarded). The loader makes one
// per instrument instance and puts it in scope around every call into the
// instance (JobOwnerScope); a jobs.v1 submit made inside such a call carries it
// to the worker. A fault there is recorded here, and the loader quarantines the
// instance on its own thread before calling it again — a worker never touches
// loader state. Shared ownership: a worker that outlives the instance still
// writes somewhere valid.
class JobOwner {
public:
    // First fault wins (later ones are still reported per job on stderr).
    void record_fault(const std::string& label, const std::string& fault);
    bool faulted() const { return faulted_.load(std::memory_order_acquire); }
    // e.g. "background job \"train\": SIGSEGV (invalid memory access)"
    std::string fault() const;

private:
    mutable std::mutex mu_;
    std::string fault_;
    std::atomic<bool> faulted_{false};
};

// Puts `owner` in scope on this thread for jobs.v1 submissions; restores the
// previous one on exit (scopes nest). `owner` must outlive the scope — it is
// held by address, so a per-frame scope costs no refcount traffic.
class JobOwnerScope {
public:
    explicit JobOwnerScope(const std::shared_ptr<JobOwner>& owner);
    ~JobOwnerScope();
    JobOwnerScope(const JobOwnerScope&) = delete;
    JobOwnerScope& operator=(const JobOwnerScope&) = delete;

    // The owner a submission on this thread is attributed to; null outside
    // any scope (a thread the instrument made itself, an embedder's own call).
    static std::shared_ptr<JobOwner> current();

private:
    const std::shared_ptr<JobOwner>* prev_;
};

// Thread-per-job v1 (docs/instruments/services/caliper-jobs-v1.md), the pattern
// extracted from an earlier instrument's train_engine (atomic stop flag polled
// by the loop; state published under a mutex). Two ways in:
//   submit()          host-internal work: trusted, NOT crash-guarded, so a
//                     fault in it still takes the host down (fail loudly). A
//                     C++ exception does not: it is caught on the worker,
//                     recorded as the job's failure, surfaced via views().
//   submit_guarded()  caliper.jobs.v1 (instrument code): fn runs under the
//                     crash guard, so a fault or an exception fails the job
//                     with the guard's reason, and the submitting instrument's
//                     JobOwner (if one was in scope) is told.
class JobSystem {
public:
    // Destruction cancels and joins every local worker before state is released.
    JobSystem();
    ~JobSystem();

    // A nonzero ID can also name an entry that failed before its function ran.
    uint64_t submit(std::string label, CaliperJobFn fn, void* user);
    struct Submission {
        uint64_t id;
        // A refusal can have an ID so the Jobs panel can show the reason.
        // A refused submission never calls its function.
        std::string refusal;
    };
    Submission submit(std::string label, std::function<void()> fn);
    // Attributed to JobOwnerScope::current() on the calling thread.
    uint64_t submit_guarded(std::string label, CaliperJobFn fn, void* user);
    void     request_cancel(uint64_t id);
    bool     is_running(uint64_t id) const;
    bool     failed(uint64_t id) const;    // a refusal or a worker failure; the message gives the reason
    float    progress_of(uint64_t id) const;

    struct JobView {
        uint64_t id = 0;
        std::string label;
        float progress = 0.0f;
        std::string message;
        bool running = false;
        bool failed = false;
    };
    std::vector<JobView> views() const;   // running jobs first, then recent

    // Read the next local job in ID order. Limit each string to text_bytes.
    std::optional<JobView> next_local_view(uint64_t after, std::size_t text_bytes) const;

    // Mirror a remote job under an app ID. Only a running view can change.
    // update_remote_view returns the cancellation request for the child.
    uint64_t add_remote_view(JobView view);
    bool update_remote_view(uint64_t id, JobView view);
    void disconnect_remote_view(uint64_t id);

    // Drop finished entries from the list (the Jobs panel's "clear" button).
    // Finished threads are joined before their Job is destroyed; running jobs
    // are untouched.
    void clear_finished();

    // Join workers after thread exit, keeping their entries for the panel.
    // submit() and views() reap on the host's behalf. Thread cleanup must
    // finish before a worker can be reaped. Returns how many were joined.
    int reap_finished();

    // Close submissions and request cancellation without waiting. The desktop
    // keeps its event and service pumps active until local and remote jobs finish.
    void request_cancel_all();
    bool has_running_jobs() const;

    // Join every local worker, including its thread-local cleanup. Never detach.
    // Keep submissions closed through the caller's instrument teardown. With
    // keep_finished, retain final local views for the child's final publication.
    bool cancel_all_and_join(bool keep_finished = false);
    // Call only after the old instrument and its state are gone.
    void resume_submissions();

    // Reacts to an OS memory-pressure level transition:
    //   - kCritical: cancels every running job, marks it failed with
    //     "refused: stopped due to critical system memory pressure", and
    //     refuses new submissions immediately until pressure subsides.
    //   - kNormal / kWarning: clears the critical refusal latch.
    void on_memory_pressure(MemoryPressureLevel level);

private:
    struct Job;
    struct RemoteJob {
        JobView view;
        bool cancel_requested = false;
        bool pressure_stopped = false;
    };
    static JobView view_of(const Job& job, std::size_t text_bytes = std::string::npos);
    Submission start(std::string label, std::function<void(const CaliperJobControl*)> fn,
                     bool guarded, std::shared_ptr<JobOwner> owner);
    Job* find(uint64_t id) const;         // caller holds mutex_
    mutable std::mutex mutex_;
    std::condition_variable joined_;
    std::size_t joins_in_progress_ = 0;
    std::vector<std::shared_ptr<Job>> jobs_;
    std::map<uint64_t, RemoteJob> remote_jobs_;
    bool stopped_ = false;
    uint64_t next_id_ = 1;
    std::atomic<bool> critical_pressure_{false};
};

} // namespace caliper_host
