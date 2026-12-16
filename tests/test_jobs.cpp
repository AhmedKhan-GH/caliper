#include <doctest/doctest.h>
#include "job_system.h"
#include "app/window_close.h"
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
using namespace caliper_host;

namespace {
class Event {
public:
    void signal() {
        std::lock_guard<std::mutex> lock(mutex_);
        ready_ = true;
        changed_.notify_all();
    }

    void wait() {
        std::unique_lock<std::mutex> lock(mutex_);
        changed_.wait(lock, [this] { return ready_; });
    }

    bool is_set() {
        std::lock_guard<std::mutex> lock(mutex_);
        return ready_;
    }

private:
    std::mutex mutex_;
    std::condition_variable changed_;
    bool ready_ = false;
};

class TestJob {
public:
    explicit TestJob(CaliperJobFn fn, void* user = nullptr) : fn_(fn), user_(user) {}

    uint64_t submit(JobSystem& js, const char* label) {
        return js.submit(label, &run, this);
    }

    uint64_t submit_guarded(JobSystem& js, const char* label) {
        return js.submit_guarded(label, &run, this);
    }

    bool accepted(const JobSystem& js, uint64_t id) {
        // A refused job can have an ID. A finished worker has already signaled entry.
        return id != 0 && (js.is_running(id) || started_.is_set());
    }

    void await_entry() { started_.wait(); }
    void wait() const { finished_.wait(); }

    void join(JobSystem& js) const {
        wait();
        // The callback and scheduler arm separate thread-exit events. Join
        // through the scheduler before any terminal-state assertion.
        js.cancel_all_and_join(true);
        js.resume_submissions();
    }

    void wait_if_accepted(JobSystem& js, uint64_t id) {
        const bool submitted = accepted(js, id);
        CHECK(submitted);
        if (submitted) join(js);
    }

private:
    static void run(void* user, const CaliperJobControl* ctl) {
        auto& job = *static_cast<TestJob*>(user);
        // Arm the event before the callback can fault. The job system sets
        // its terminal state after the callback and before thread exit.
        job.exited_.set_value_at_thread_exit();
        job.started_.signal();
        job.fn_(job.user_, ctl);
    }

    CaliperJobFn fn_;
    void* user_;
    Event started_;
    std::promise<void> exited_;
    std::future<void> finished_ = exited_.get_future();
};

struct ReleaseOnExit {
    Event& release;
    TestJob& job;
    ~ReleaseOnExit() {
        release.signal();
        job.wait();
    }
};

void observe_cancel(const CaliperJobControl* ctl) {
    // Shutdown exposes cancellation through the flag only.
    while (!ctl->cancelled(ctl))
        std::this_thread::yield();
}

} // namespace

TEST_CASE("jobs: runs to completion, progress reported") {
    std::atomic<bool> ran{false};
    auto fn = [](void* user, const CaliperJobControl* ctl) {
        ctl->progress(ctl, 1.0f, "done");
        static_cast<std::atomic<bool>*>(user)->store(true);
    };
    TestJob job(fn, &ran);
    JobSystem js;
    const uint64_t id = job.submit(js, "t");
    REQUIRE(job.accepted(js, id));
    job.join(js);
    CHECK_FALSE(js.is_running(id));
    CHECK(ran.load());
    CHECK(js.progress_of(id) == doctest::Approx(1.0f));
}

TEST_CASE("jobs: worker observes cancel before completion" * doctest::test_suite("nightly")) {
    struct State {
        Event ready, release;
        bool cancelled_before_request = false;
        bool cancelled_after_request = false;
    } state;
    auto fn = [](void* user, const CaliperJobControl* ctl) {
        auto& s = *static_cast<State*>(user);
        s.cancelled_before_request = ctl->cancelled(ctl);
        s.ready.signal();
        s.release.wait();
        s.cancelled_after_request = ctl->cancelled(ctl);
    };
    TestJob job(fn, &state);
    JobSystem js;
    const uint64_t id = job.submit(js, "cancel");
    REQUIRE(job.accepted(js, id));
    ReleaseOnExit cleanup{state.release, job};
    state.ready.wait();
    const bool was_running = js.is_running(id);
    js.request_cancel(id);
    state.release.signal();
    job.join(js);
    CHECK_FALSE(state.cancelled_before_request);
    CHECK(was_running);
    CHECK(state.cancelled_after_request);
    CHECK_FALSE(js.is_running(id));
}

TEST_CASE("jobs: progress + message visible in views") {
    struct State {
        Event published, release;
        bool cancelled = false;
    } state;
    auto fn = [](void* user, const CaliperJobControl* ctl) {
        auto& s = *static_cast<State*>(user);
        ctl->progress(ctl, 0.5f, "halfway");
        s.published.signal();
        s.release.wait();
        s.cancelled = ctl->cancelled(ctl);
    };
    TestJob job(fn, &state);
    JobSystem js;
    const uint64_t id = job.submit(js, "labelled");
    REQUIRE(job.accepted(js, id));
    ReleaseOnExit cleanup{state.release, job};
    state.published.wait();
    const float progress = js.progress_of(id);
    const auto vs = js.views();
    js.request_cancel(id);
    state.release.signal();
    job.join(js);
    CHECK(progress == 0.5f);
    CHECK_FALSE(vs.empty());
    bool found = false;
    for (const auto& v : vs)
        if (v.id == id) {
            found = true;
            CHECK(v.label == "labelled");
            CHECK(v.message == "halfway");
            CHECK(v.running);
        }
    CHECK(found);
    CHECK(state.cancelled);
}

TEST_CASE("jobs: unknown id is inert") {
    JobSystem js;
    CHECK_FALSE(js.is_running(424242));
    CHECK(js.progress_of(424242) == 0.0f);
    js.request_cancel(424242);  // no crash
}

TEST_CASE("jobs: destructor cancels and joins") {
    std::atomic<bool> exited{false};
    auto fn = [](void* user, const CaliperJobControl* ctl) {
        observe_cancel(ctl);
        static_cast<std::atomic<bool>*>(user)->store(true);
    };
    TestJob job(fn, &exited);
    {
        JobSystem js;
        const uint64_t id = job.submit(js, "forever");
        REQUIRE(job.accepted(js, id));
        job.await_entry();
    }
    const bool exited_at_shutdown = exited.load();
    job.wait();
    CHECK(exited_at_shutdown);
}

TEST_CASE("jobs: a close callback waits for shutdown before the save decision") {
    struct State {
        Event stopping, release;
    } state;
    TestJob job([](void* user, const CaliperJobControl* ctl) {
        auto& state = *static_cast<State*>(user);
        observe_cancel(ctl);
        state.stopping.signal();
        state.release.wait();
    }, &state);
    JobSystem js;
    const uint64_t id = job.submit(js, "held cleanup");
    REQUIRE(job.accepted(js, id));
    job.await_entry();
    std::thread shutdown([&] { js.cancel_all_and_join(true); });
    state.stopping.wait();
    WindowCloseRequest close;
    bool transition = true, close_flag = true, unsaved = true;
    int save_decisions = 0;
    const auto callback = [&] {
        close.request(transition, [&](bool value) { close_flag = value; }, [&] {
            ++save_decisions;
            return unsaved;
        });
    };
    // This is the GLFW callback contract: the close flag is already set.
    callback();
    CHECK_FALSE(close_flag);
    CHECK(save_decisions == 0);
    state.release.signal();
    shutdown.join();
    transition = false;
    close.resume([&] { close_flag = true; callback(); });
    CHECK(save_decisions == 1);
    CHECK_FALSE(close_flag);
    CHECK(unsaved);
    // Cancel leaves the app open. The retained request is consumed only once.
    close.resume([&] { close_flag = true; callback(); });
    CHECK(save_decisions == 1);
    CHECK_FALSE(close_flag);
    unsaved = false;
    close_flag = true;
    callback();
    CHECK(close_flag);
    CHECK(save_decisions == 2);
}

TEST_CASE("jobs: shutdown retains state and refuses submissions until teardown ends") {
    struct State {
        Event cleanup, release;
        bool done = false;
    } state;
    auto fn = [](void* user, const CaliperJobControl* ctl) {
        auto& state = *static_cast<State*>(user);
        observe_cancel(ctl);
        state.cleanup.signal();
        state.release.wait();
        state.done = true;
    };
    TestJob job(fn, &state);
    JobSystem js;
    const uint64_t id = job.submit(js, "late-writer");
    REQUIRE(job.accepted(js, id));
    job.await_entry();
    Event joined;
    std::thread shutdown([&] {
        js.cancel_all_and_join();
        joined.signal();
    });
    state.cleanup.wait();
    CHECK_FALSE(joined.is_set());
    CHECK(js.is_running(id));
    const auto views = js.views();
    CHECK(views.size() == 1);
    if (!views.empty()) CHECK(views.front().message == "Stop requested.");
    std::atomic<bool> unexpected{false};
    const auto refused = js.submit("during shutdown", [&] { unexpected.store(true); });
    CHECK(refused.id == 0);
    CHECK_FALSE(refused.refusal.empty());
    js.request_cancel(id); // Available while another thread joins the worker.
    state.release.signal();
    shutdown.join();
    CHECK(state.done);
    CHECK(joined.is_set());
    CHECK(js.views().empty());
    CHECK(js.submit("before teardown", [] {}).id == 0);
    js.resume_submissions();
    const auto resumed = js.submit("after teardown", [] {});
    CHECK(resumed.id != 0);
    CHECK_FALSE(unexpected.load());
}

TEST_CASE("jobs: keep_finished retains final cancellation and failure views") {
    TestJob cancelled([](void*, const CaliperJobControl* ctl) { observe_cancel(ctl); });
    TestJob failed([](void*, const CaliperJobControl*) { throw std::runtime_error("cleanup failure"); });
    JobSystem js;
    const uint64_t cancelled_id = cancelled.submit(js, "cancelled");
    const uint64_t failed_id = failed.submit(js, "failed");
    REQUIRE(cancelled.accepted(js, cancelled_id));
    REQUIRE(failed.accepted(js, failed_id));
    cancelled.await_entry();
    failed.wait();
    CHECK(js.cancel_all_and_join(true));
    auto view = js.next_local_view(0, 1024);
    REQUIRE(view.has_value());
    CHECK(view->id == cancelled_id);
    CHECK_FALSE(view->running);
    CHECK_FALSE(view->failed);
    CHECK(view->message == "Stopped.");
    view = js.next_local_view(cancelled_id, 1024);
    REQUIRE(view.has_value());
    CHECK(view->id == failed_id);
    CHECK_FALSE(view->running);
    CHECK(view->failed);
    CHECK(view->message.find("cleanup failure") != std::string::npos);
    CHECK(js.submit("closed", [] {}).id == 0);
}

TEST_CASE("jobs: concurrent jobs get distinct ids and all finish") {
    std::atomic<int> done{0};
    auto fn = [](void* user, const CaliperJobControl*) {
        static_cast<std::atomic<int>*>(user)->fetch_add(1);
    };
    TestJob first(fn, &done), second(fn, &done), third(fn, &done);
    JobSystem js;
    const uint64_t a = first.submit(js, "a");
    const uint64_t b = second.submit(js, "b");
    const uint64_t c = third.submit(js, "c");
    CHECK(a != b);
    CHECK(b != c);
    CHECK(a != c);
    first.wait_if_accepted(js, a);
    second.wait_if_accepted(js, b);
    third.wait_if_accepted(js, c);
    CHECK(done.load() == 3);
}

TEST_CASE("jobs: a throwing fn fails the job, not the host") {
    // An exception escaping a std::thread is std::terminate — the whole host
    // gone for one bad job. The worker must catch it and report it instead.
    auto fn = [](void*, const CaliperJobControl* ctl) {
        ctl->progress(ctl, 0.25f, "about to throw");
        throw std::runtime_error("boom");
    };
    TestJob job(fn);
    JobSystem js;
    const uint64_t id = job.submit(js, "thrower");
    REQUIRE(job.accepted(js, id));
    job.join(js);
    CHECK_FALSE(js.is_running(id));
    CHECK(js.failed(id));
    CHECK(js.progress_of(id) == doctest::Approx(0.25f));   // progress kept
    bool found = false;
    for (auto& v : js.views())
        if (v.id == id) {
            found = true;
            CHECK(v.failed);
            CHECK_FALSE(v.running);
            CHECK(v.message.find("boom") != std::string::npos);
        }
    CHECK(found);
    // The host (this test process) is alive to assert all of the above, and
    // an unrelated job still runs after the failure.
    std::atomic<bool> ran{false};
    auto ok = [](void* user, const CaliperJobControl*) {
        static_cast<std::atomic<bool>*>(user)->store(true);
    };
    TestJob after(ok, &ran);
    const uint64_t id2 = after.submit(js, "after");
    REQUIRE(after.accepted(js, id2));
    after.join(js);
    CHECK_FALSE(js.is_running(id2));
    CHECK(ran.load());
    CHECK_FALSE(js.failed(id2));
}

TEST_CASE("jobs: a non-std exception is contained with a generic message") {
    TestJob job([](void*, const CaliperJobControl*) { throw 42; });
    JobSystem js;
    const uint64_t id = job.submit(js, "thrower-int");
    REQUIRE(job.accepted(js, id));
    job.join(js);
    CHECK_FALSE(js.is_running(id));
    CHECK(js.failed(id));
    bool found = false;
    for (auto& v : js.views())
        if (v.id == id) {
            found = true;
            CHECK(v.failed);
            CHECK(v.message.find("exception") != std::string::npos);
        }
    CHECK(found);
}

TEST_CASE("jobs: shutdown cancels every worker before it joins either worker") {
    struct State {
        Event cancelled, release;
        static void run(void* user, const CaliperJobControl* ctl) {
            auto& state = *static_cast<State*>(user);
            observe_cancel(ctl);
            state.cancelled.signal();
            state.release.wait();
        }
    } first, second;
    TestJob first_job(&State::run, &first), second_job(&State::run, &second);
    JobSystem js;
    const uint64_t a = first_job.submit(js, "first");
    const uint64_t b = second_job.submit(js, "second");
    REQUIRE(first_job.accepted(js, a));
    REQUIRE(second_job.accepted(js, b));
    std::thread shutdown([&] { js.cancel_all_and_join(); });
    first.cancelled.wait();
    second.cancelled.wait();
    first.release.signal();
    second.release.signal();
    shutdown.join();
    CHECK_FALSE(js.has_running_jobs());
}

TEST_CASE("jobs: views do not join a worker before its thread cleanup ends") {
    struct State {
        JobSystem* jobs = nullptr;
        Event cleanup, release;
        bool inspected = false;
    } state;
    struct AtExit {
        State* state;
        ~AtExit() {
            state->cleanup.signal();
            state->release.wait();
            // Thread cleanup may itself use the scheduler. No scheduler lock
            // can remain held by a join on this thread.
            state->inspected = !state->jobs->views().empty();
        }
    };
    TestJob job([](void* user, const CaliperJobControl*) {
        thread_local AtExit cleanup{static_cast<State*>(user)};
        (void)cleanup;
    }, &state);
    JobSystem js;
    state.jobs = &js;
    const uint64_t id = job.submit(js, "thread cleanup");
    REQUIRE(job.accepted(js, id));
    ReleaseOnExit release{state.release, job};
    state.cleanup.wait();
    CHECK(js.is_running(id));
    CHECK(js.has_running_jobs());
    CHECK(js.reap_finished() == 0);
    const auto views = js.views();
    CHECK(views.size() == 1);
    if (!views.empty()) CHECK(views.front().running);
    state.release.signal();
    job.join(js);
    CHECK(state.inspected);
    CHECK(js.reap_finished() == 0);
}

TEST_CASE("jobs: a completed result wins a later cancellation request") {
    TestJob job([](void*, const CaliperJobControl* ctl) { ctl->progress(ctl, 1.0f, "Saved."); });
    JobSystem js;
    const uint64_t id = job.submit(js, "save");
    REQUIRE(job.accepted(js, id));
    job.wait();
    js.request_cancel(id);
    js.cancel_all_and_join(true);
    const auto view = js.next_local_view(0, 1024);
    REQUIRE(view.has_value());
    CHECK(view->message == "Saved.");
    CHECK_FALSE(view->running);
    CHECK_FALSE(view->failed);
}

TEST_CASE("jobs: a completed result survives an observed Stop request") {
    TestJob job([](void*, const CaliperJobControl* ctl) {
        observe_cancel(ctl);
        // The operation finished as cancellation arrived. Keep its result.
        ctl->progress(ctl, 1.0f, "Saved.");
    });
    JobSystem js;
    const uint64_t id = job.submit(js, "save");
    REQUIRE(job.accepted(js, id));
    job.await_entry();
    js.cancel_all_and_join(true);
    const auto view = js.next_local_view(0, 1024);
    REQUIRE(view.has_value());
    CHECK(view->message == "Saved.");
    CHECK_FALSE(view->running);
    CHECK_FALSE(view->failed);
}

TEST_CASE("jobs: shutdown forwards cancellation to existing and newly announced remote jobs") {
    JobSystem js;
    JobSystem::JobView view;
    view.label = "remote";
    view.running = true;
    const uint64_t existing = js.add_remote_view(view);
    js.request_cancel_all();
    CHECK(js.update_remote_view(existing, view));
    const uint64_t late = js.add_remote_view(view);
    CHECK(js.update_remote_view(late, view));
    CHECK(js.has_running_jobs());
    for (const auto& pending : js.views()) CHECK(pending.message == "Stop requested.");
    view.running = false;
    view.message = "Stopped.";
    CHECK_FALSE(js.update_remote_view(existing, view));
    CHECK(js.has_running_jobs());
    CHECK_FALSE(js.update_remote_view(late, view));
    CHECK_FALSE(js.has_running_jobs());
    for (const auto& finished : js.views()) CHECK(finished.message == "Stopped.");
}

TEST_CASE("jobs: joined workers stay visible until clear_finished") {
    // Retain the entries while the scheduler confirms thread exit. Clearing
    // the panel must then remove entries without another join.
    auto fn = [](void*, const CaliperJobControl*) {};
    TestJob first(fn), second(fn);
    JobSystem js;
    const uint64_t id = first.submit(js, "quick");
    REQUIRE(first.accepted(js, id));
    first.join(js);
    CHECK_FALSE(js.is_running(id));
    CHECK(js.reap_finished() == 0);        // already joined, never twice
    CHECK(js.views().size() == 1);         // still listed for the panel

    const uint64_t id2 = second.submit(js, "quick-2");
    REQUIRE(second.accepted(js, id2));
    second.join(js);
    CHECK_FALSE(js.is_running(id2));
    (void)js.views();                      // the panel keeps the joined entries
    CHECK(js.reap_finished() == 0);
    js.clear_finished();                   // still drops them, nothing to join
    CHECK(js.views().empty());
}

// ---------------------------------------------------------------------------
// Guarded jobs (submit_guarded = caliper.jobs.v1's path): instrument code under
// the crash guard. A fault or an exception fails the job with the guard's
// reason; the host keeps running and later jobs still run. The fault is pinned
// on the JobOwner in scope at submit time, for the loader to quarantine.
// ---------------------------------------------------------------------------
namespace {
bool names_a_fault(const std::string& text) {
    // POSIX "SIGSEGV (...)" / "SIGBUS (...)" (macOS arm64 reports either for
    // a null write); Windows "SEH exception 0x...".
    return text.find("SIG") != std::string::npos ||
           text.find("SEH") != std::string::npos;
}
std::string message_of(JobSystem& js, uint64_t id) {
    for (auto& v : js.views())
        if (v.id == id) return v.message;
    return {};
}
void null_write(void*, const CaliperJobControl*) {
    volatile int* p = nullptr;
    *p = 1;
}
void mark_ran(void* user, const CaliperJobControl*) {
    static_cast<std::atomic<bool>*>(user)->store(true);
}
} // namespace

TEST_CASE("jobs: an instrument job that segfaults fails the job, not the host") {
    TestJob job(&null_write);
    JobSystem js;
    const uint64_t id = job.submit_guarded(js, "segv");
    REQUIRE(job.accepted(js, id));
    job.join(js);
    CHECK_FALSE(js.is_running(id));
    CHECK(js.failed(id));
    const std::string msg = message_of(js, id);
    CHECK(msg.rfind("failed: ", 0) == 0);
    CHECK(names_a_fault(msg));
    // The host (this test process) is alive, and later jobs — guarded and
    // host-internal — still run on fresh workers.
    std::atomic<bool> ran_guarded{false}, ran_host{false};
    TestJob guarded(&mark_ran, &ran_guarded), host(&mark_ran, &ran_host);
    const uint64_t g = guarded.submit_guarded(js, "after-guarded");
    const uint64_t h = host.submit(js, "after-host");
    guarded.wait_if_accepted(js, g);
    host.wait_if_accepted(js, h);
    CHECK_FALSE(js.is_running(g));
    CHECK_FALSE(js.is_running(h));
    CHECK(ran_guarded.load());
    CHECK(ran_host.load());
    CHECK_FALSE(js.failed(g));
    CHECK_FALSE(js.failed(h));
}

TEST_CASE("jobs: an instrument job that throws fails with the exception named") {
    auto fn = [](void*, const CaliperJobControl* ctl) {
        ctl->progress(ctl, 0.5f, "about to throw");
        throw std::runtime_error("instrument boom");
    };
    TestJob job(fn);
    JobSystem js;
    const uint64_t id = job.submit_guarded(js, "thrower");
    REQUIRE(job.accepted(js, id));
    job.join(js);
    CHECK_FALSE(js.is_running(id));
    CHECK(js.failed(id));
    CHECK(js.progress_of(id) == doctest::Approx(0.5f));
    const std::string msg = message_of(js, id);
    CHECK(msg.find("exception") != std::string::npos);
    CHECK(msg.find("instrument boom") != std::string::npos);
}

TEST_CASE("jobs: a guarded job's fault is recorded on the owner in scope at submit") {
    TestJob job(&null_write);
    JobSystem js;
    auto owner = std::make_shared<JobOwner>();
    uint64_t id = 0;
    {
        JobOwnerScope scope(owner);
        CHECK(JobOwnerScope::current() == owner);
        id = job.submit_guarded(js, "owned");
    }
    CHECK(JobOwnerScope::current() == nullptr);      // scope restored
    REQUIRE(job.accepted(js, id));
    job.join(js);
    CHECK_FALSE(js.is_running(id));
    CHECK(owner->faulted());
    CHECK(owner->fault().find("background job \"owned\"") != std::string::npos);
    CHECK(names_a_fault(owner->fault()));

    SUBCASE("a job submitted by an owned job inherits the owner") {
        auto parent_owner = std::make_shared<JobOwner>();
        struct Child {
            JobSystem& js;
            TestJob job{&null_write};
            uint64_t id = 0;
        } child{js};
        auto parent = [](void* user, const CaliperJobControl*) {
            auto& c = *static_cast<Child*>(user);
            c.id = c.job.submit_guarded(c.js, "child");
        };
        TestJob parent_job(parent, &child);
        uint64_t parent_id = 0;
        {
            JobOwnerScope scope(parent_owner);
            parent_id = parent_job.submit_guarded(js, "parent");
        }
        REQUIRE(parent_job.accepted(js, parent_id));
        parent_job.join(js);
        REQUIRE(child.job.accepted(js, child.id));
        child.job.join(js);
        CHECK(parent_owner->faulted());
        CHECK(parent_owner->fault().find("\"child\"") != std::string::npos);
    }
    SUBCASE("outside any scope the job still fails, unattributed") {
        TestJob loose_job(&null_write);
        const uint64_t loose = loose_job.submit_guarded(js, "loose");
        REQUIRE(loose_job.accepted(js, loose));
        loose_job.join(js);
        CHECK_FALSE(js.is_running(loose));
        CHECK(js.failed(loose));
        CHECK(owner->fault().find("\"owned\"") != std::string::npos);  // first wins
    }
}

TEST_CASE("jobs: a bad progress message faults outside the message lock") {
    // ctl->progress copies the instrument's string before taking msg_mutex. Were
    // the copy made under the lock, the guard's siglongjmp would leave the
    // mutex held: the job's own failure report and every later views() (the
    // Jobs panel, each frame) would block on it forever.
    auto fn = [](void*, const CaliperJobControl* ctl) {
        ctl->progress(ctl, 0.75f, reinterpret_cast<const char*>(uintptr_t{8}));
    };
    TestJob job(fn);
    JobSystem js;
    const uint64_t id = job.submit_guarded(js, "bad-msg");
    REQUIRE(job.accepted(js, id));
    job.join(js);
    CHECK_FALSE(js.is_running(id));
    const std::string msg = message_of(js, id);
    CHECK(js.failed(id));
    CHECK(names_a_fault(msg));
}
