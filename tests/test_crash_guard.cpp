#include <doctest/doctest.h>
#include "../src/caliper_codes.gen.h"
#include "builder/app_session.h"
#include "crash_guard.h"
#include "host_cli.h"
#include "instrument_loader.h"
#include "instrument_process/launch.h"
#include "job_system.h"
#include "net/json.h"
#include "test_temp.h"
#include <caliper/fixture_host.h>
#include <caliper/services/jobs_v1.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
#ifdef _WIN32
// POSIX setenv/unsetenv don't exist on MSVC; _putenv_s with "" removes.
#define setenv(k, v, overwrite) _putenv_s(k, v)
#define unsetenv(k) _putenv_s(k, "")
#else
#include <csignal>
#include <sys/wait.h>
#include <unistd.h>
#endif
using namespace caliper_host;

static bool names_a_fault(const std::string& fault) {
    // POSIX guard reports "SIGSEGV (...)" / "SIGBUS (...)", Windows "SEH ...".
    return fault.find("SIG") != std::string::npos ||
           fault.find("SEH") != std::string::npos;
}

#if defined(__SANITIZE_THREAD__)
constexpr bool kThreadSanitizer = true;
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
constexpr bool kThreadSanitizer = true;
#else
constexpr bool kThreadSanitizer = false;
#endif
#else
constexpr bool kThreadSanitizer = false;
#endif

bool skip_deliberate_fault() {
    // TSan's stack and shadow memory change how deliberate memory faults arrive.
    // In particular, the recursion can spin instead of reaching its guard page.
    if constexpr (kThreadSanitizer) {
        MESSAGE("deliberate memory fault skipped under ThreadSanitizer");
        return true;
    }
    return false;
}

#ifndef _WIN32
static bool expected_termination_signal(int status) {
    const int signal = WTERMSIG(status);
    bool expected = signal == SIGSEGV || signal == SIGBUS;
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
    expected = expected || signal == SIGABRT;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || __has_feature(undefined_behavior_sanitizer)
    expected = expected || signal == SIGABRT;
#endif
#endif
    return expected;
}
#endif

TEST_CASE("guard: normal call passes through, side effects run") {
    int x = 0;
    auto r = guarded_call([&] { x = 42; });
    CHECK(r.ok);
    CHECK(r.fault.empty());
    CHECK(r.kind == FaultKind::None);
    CHECK(x == 42);
}

TEST_CASE("guard: null write is contained and named") {
    if (skip_deliberate_fault()) return;
    auto r = guarded_call([] {
        volatile int* p = nullptr;
        *p = 1;
    });
    CHECK_FALSE(r.ok);
    // macOS arm64 reports EXC_BAD_ACCESS as SIGSEGV or SIGBUS — accept either.
    // The Windows guard reports "SEH exception 0x...".
    CHECK(names_a_fault(r.fault));
}

TEST_CASE("guard: handlers restore — ok call after a crash works") {
    if (skip_deliberate_fault()) return;
    (void)guarded_call([] { volatile int* p = nullptr; *p = 1; });
    int x = 0;
    auto r = guarded_call([&] { x = 7; });
    CHECK(r.ok);
    CHECK(x == 7);
}

TEST_CASE("guard: C++ exception is contained and named") {
    auto r = guarded_call([] { throw std::runtime_error("instrument said no"); });
    CHECK_FALSE(r.ok);
    CHECK(r.fault.find("exception") != std::string::npos);
    CHECK(r.fault.find("instrument said no") != std::string::npos);
    CHECK(r.kind == FaultKind::Exception);
    // And the guard is re-armed: a fault right after is still contained.
    auto f = guarded_call([] { volatile int* p = nullptr; *p = 1; });
    CHECK_FALSE(f.ok);
    CHECK(names_a_fault(f.fault));
    CHECK(f.kind == FaultKind::Signal);
}

TEST_CASE("guard: non-std exception is contained") {
    auto r = guarded_call([] { throw 42; });
    CHECK_FALSE(r.ok);
    CHECK(r.fault.find("exception") != std::string::npos);
    CHECK(r.kind == FaultKind::Exception);
}

TEST_CASE("guard: fault_kind_of reads a reason's kind, erring toward signal") {
    // The guard's own texts, bare and as a background job reports them.
    CHECK(fault_kind_of("") == FaultKind::None);
    CHECK(fault_kind_of("C++ exception: boom") == FaultKind::Exception);
    CHECK(fault_kind_of("C++ exception (non-std type)") == FaultKind::Exception);
    CHECK(fault_kind_of("background job \"train\": C++ exception: no data") ==
          FaultKind::Exception);
    CHECK(fault_kind_of("SIGSEGV (invalid memory access)") == FaultKind::Signal);
    CHECK(fault_kind_of("background job \"train\": SIGBUS (bad memory "
                        "alignment/mapping)") == FaultKind::Signal);
    CHECK(fault_kind_of("SEH exception 0xC0000005") == FaultKind::Signal);
    // MSVC's report of a C++ throw it could not unwind is an SEH code: a
    // signal, so no in-process restart.
    CHECK(fault_kind_of("SEH exception 0xE06D7363") == FaultKind::Signal);
    // An instrument chooses its job labels and exception texts. A label that
    // reads like an exception cannot make a signal restartable, and an
    // exception whose text ends like a signal errs the safe way.
    CHECK(fault_kind_of("background job \"C++ exception: x\": SIGSEGV "
                        "(invalid memory access)") == FaultKind::Signal);
    CHECK(fault_kind_of("C++ exception: saw SIGILL (illegal instruction)") ==
          FaultKind::Signal);
    // Anything the guard never wrote is not trusted as an exception.
    CHECK(fault_kind_of("crashed") == FaultKind::Signal);
}

namespace {
// Recursion the optimizer cannot flatten: the depth is runtime, the frame is
// written through volatile, and the call goes through a volatile pointer.
int (*volatile g_recurse)(int) = nullptr;
int recurse(int depth) {
    volatile char frame[1024];
    frame[0] = static_cast<char>(depth);
    frame[sizeof frame - 1] = frame[0];
    return g_recurse(depth + 1) + frame[sizeof frame - 1];
}
} // namespace

TEST_CASE("guard: stack overflow is contained") {
    if (skip_deliberate_fault()) return;
    // The fault lands on the guard page with no stack left for a handler —
    // only the per-thread alternate stack makes this catchable at all.
    g_recurse = &recurse;
    auto r = guarded_call([] { (void)g_recurse(0); });
    CHECK_FALSE(r.ok);
    CHECK(names_a_fault(r.fault));
    CHECK(r.kind == FaultKind::Signal);
    // The guard must still work on this thread afterwards, for an ordinary
    // fault and for a second overflow.
    auto f = guarded_call([] { volatile int* p = nullptr; *p = 1; });
    CHECK_FALSE(f.ok);
    auto again = guarded_call([] { (void)g_recurse(0); });
    CHECK_FALSE(again.ok);
    CHECK(names_a_fault(again.fault));
    int x = 0;
    CHECK(guarded_call([&] { x = 1; }).ok);
    CHECK(x == 1);
}

static bool names_exception(const std::string& text, const char* what) {
    // POSIX reports "C++ exception: <what>". MSVC under /EHsc may not unwind a
    // C++ throw through an extern "C" function pointer, in which case the SEH
    // frame reports it as "SEH exception 0xE06D7363" — still a quarantine.
    return text.find(what) != std::string::npos ||
           text.find("SEH") != std::string::npos;
}

TEST_CASE("guard: exception thrown by an instrument quarantines it, host survives") {
    // Same loader path as the fault-in-frame case in test_loader.cpp, with a
    // C++ throw instead of the null write. The CALIPER_INSTRUMENT sugar (hello)
    // catches at the ABI boundary, as it should, so the fixture is a raw
    // descriptor that doesn't: the exception reaches the loader's
    // guarded_call and the instrument quarantines exactly as it would for a
    // signal, naming the exception.
    caliper::testing::FixtureHost fx;
    CaliperFrameInfo fi{}; fi.struct_size = sizeof fi;
    const HostCaps caps{4, "0.6.0", {"caliper.ui.v1", "caliper.log.v1"}};
    auto find_throwing = [](InstrumentLoader& L) {
        for (int k = 0; k < L.count(); k++)
            if (L.at(k).manifest.id == "ai.caliperapp.test.throwing") return k;
        return -1;
    };

    SUBCASE("thrown from frame()") {
        unsetenv("CALIPER_THROWING_WHERE");            // fixture default
        InstrumentLoader L(caps, CALIPER_TEST_DATA_ROOT);
        L.scan(CALIPER_TEST_FIXTURES_DIR);
        int i = find_throwing(L);
        REQUIRE(i >= 0);
        REQUIRE(L.launch(i, *fx.host()));
        CHECK_FALSE(L.frame(i, fi));                   // throw -> quarantined
        CHECK(L.at(i).status == InstrumentStatus::Quarantined);
        CHECK(L.at(i).status_text.find("frame()") != std::string::npos);
        CHECK(names_exception(L.at(i).status_text, "throwing_instrument.frame"));
        CHECK_FALSE(L.frame(i, fi));                   // never called again
    }
    SUBCASE("thrown from initialize()") {
        setenv("CALIPER_THROWING_WHERE", "initialize", 1);
        InstrumentLoader L(caps, CALIPER_TEST_DATA_ROOT);
        L.scan(CALIPER_TEST_FIXTURES_DIR);
        int i = find_throwing(L);
        REQUIRE(i >= 0);
        CHECK_FALSE(L.launch(i, *fx.host()));
        CHECK(L.at(i).status == InstrumentStatus::Quarantined);
        CHECK(L.at(i).status_text.find("initialize()") != std::string::npos);
        CHECK(names_exception(L.at(i).status_text, "throwing_instrument.initialize"));
        unsetenv("CALIPER_THROWING_WHERE");
    }
    // The host (this test process) is alive to assert all of the above.
}

namespace {
// Hang guard: stops a stuck test, not a speed bar.
bool wait_for(const std::function<bool()>& pred, int ms) {
    const auto until = std::chrono::steady_clock::now() +
                       std::chrono::milliseconds(ms);
    while (std::chrono::steady_clock::now() < until) {
        if (pred()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return pred();
}
bool all_finished(JobSystem& js) {
    auto vs = js.views();
    for (auto& v : vs)
        if (v.running) return false;
    return !vs.empty();
}

// caliper.jobs.v1 over a test-owned JobSystem: host_services.cpp's thunks
// minus the process-wide store. C tables carry no user data, hence the static.
JobSystem* g_test_jobs = nullptr;
uint64_t tj_submit(const char* label, CaliperJobFn fn, void* user) {
    return g_test_jobs->submit_guarded(label ? label : "(job)", fn, user);
}
void  tj_cancel(uint64_t id)   { g_test_jobs->request_cancel(id); }
bool  tj_running(uint64_t id)  { return g_test_jobs->is_running(id); }
float tj_progress(uint64_t id) { return g_test_jobs->progress_of(id); }
const CaliperJobsV1 kTestJobs = {sizeof(CaliperJobsV1), &tj_submit, &tj_cancel,
                                 &tj_running, &tj_progress};
} // namespace

TEST_CASE("guard: a fault in an instrument's background job quarantines the instrument") {
    if (skip_deliberate_fault()) return;
    // The fixture submits a jobs.v1 job from its first frame(); the JOB fails
    // and frame() itself returns normally. The loader had its JobOwnerScope up
    // around that frame(), so the fault is pinned on the instrument, which is
    // quarantined before its next call — exactly like a fault in frame().
    JobSystem js;
    g_test_jobs = &js;
    caliper::testing::FixtureHost fx;
    fx.provide(CALIPER_JOBS_V1, &kTestJobs);
    CaliperFrameInfo fi{}; fi.struct_size = sizeof fi;
    const HostCaps caps{4, "0.6.0",
                        {"caliper.ui.v1", "caliper.log.v1", "caliper.jobs.v1"}};
    auto launch_and_fail_a_job = [&](InstrumentLoader& L, const char* where) {
        setenv("CALIPER_THROWING_WHERE", where, 1);
        L.scan(CALIPER_TEST_FIXTURES_DIR);
        int i = -1;
        for (int k = 0; k < L.count(); k++)
            if (L.at(k).manifest.id == "ai.caliperapp.test.throwing") i = k;
        REQUIRE(i >= 0);
        REQUIRE(L.launch(i, *fx.host()));
        CHECK(L.frame(i, fi));                       // submits; frame is fine
        REQUIRE(wait_for([&] { return all_finished(js); }, 2000));
        CHECK(js.views().front().failed);
        CHECK(L.at(i).status == InstrumentStatus::Active);   // not yet: next call
        return i;
    };

    SUBCASE("memory fault in the job") {
        InstrumentLoader L(caps, CALIPER_TEST_DATA_ROOT);
        const int i = launch_and_fail_a_job(L, "job-fault");
        CHECK_FALSE(L.frame(i, fi));                 // quarantined, not called
        CHECK(L.at(i).status == InstrumentStatus::Quarantined);
        CHECK(L.at(i).status_text.find("crashed in background job") !=
              std::string::npos);
        CHECK(names_a_fault(L.at(i).status_text));
        CHECK(L.at(i).instance == nullptr);          // abandoned, never destroyed
        CHECK_FALSE(L.frame(i, fi));                 // never called again
    }
    SUBCASE("exception thrown by the job") {
        InstrumentLoader L(caps, CALIPER_TEST_DATA_ROOT);
        const int i = launch_and_fail_a_job(L, "job");
        CHECK_FALSE(L.frame(i, fi));
        CHECK(L.at(i).status == InstrumentStatus::Quarantined);
        CHECK(names_exception(L.at(i).status_text, "throwing_instrument.job"));
    }
    SUBCASE("going home after the job faulted abandons, not cleans up") {
        InstrumentLoader L(caps, CALIPER_TEST_DATA_ROOT);
        const int i = launch_and_fail_a_job(L, "job-fault");
        L.teardown(i);                               // the Home path
        CHECK(L.at(i).status == InstrumentStatus::Quarantined);
        CHECK(L.at(i).instance == nullptr);
    }
    unsetenv("CALIPER_THROWING_WHERE");
    // The host (this test process) is alive, and the job system still works.
    std::atomic<bool> ran{false};
    uint64_t id = js.submit("after", [](void* u, const CaliperJobControl*) {
        static_cast<std::atomic<bool>*>(u)->store(true);
    }, &ran);
    CHECK(wait_for([&] { return !js.is_running(id); }, 2000));
    CHECK(ran.load());
    g_test_jobs = nullptr;
}

TEST_CASE("loader: restart is offered after a C++ exception, refused after a signal") {
    if (skip_deliberate_fault()) return;
    // A quarantine by exception keeps the instance (the stack unwound, its
    // destructors ran) and restart() unloads it and launches a fresh one; a
    // quarantine by signal abandons it and restart() refuses, since memory
    // the old instance may have corrupted is still this process's.
    JobSystem js;
    g_test_jobs = &js;
    caliper::testing::FixtureHost fx;
    fx.provide(CALIPER_JOBS_V1, &kTestJobs);
    CaliperFrameInfo fi{}; fi.struct_size = sizeof fi;
    const HostCaps caps{4, "0.6.0",
                        {"caliper.ui.v1", "caliper.log.v1", "caliper.jobs.v1"}};
    auto count = [&](const char* line) {
        int n = 0;
        for (const auto& l : fx.log_lines()) n += l == line;
        return n;
    };
    auto launch_in = [&](InstrumentLoader& L, const char* where) {
        setenv("CALIPER_THROWING_WHERE", where, 1);
        L.scan(CALIPER_TEST_FIXTURES_DIR);
        int i = -1;
        for (int k = 0; k < L.count(); k++)
            if (L.at(k).manifest.id == "ai.caliperapp.test.throwing") i = k;
        REQUIRE(i >= 0);
        return i;
    };
    // The fresh instance must not fail again: the fixture fails nowhere now.
    auto restart_ok = [&](InstrumentLoader& L, int i) {
        setenv("CALIPER_THROWING_WHERE", "none", 1);
        REQUIRE(L.restart(i, *fx.host()));
        CHECK(L.at(i).status == InstrumentStatus::Active);
        CHECK(L.at(i).fault_kind == FaultKind::None);
        CHECK(L.at(i).stale_instance == nullptr);
        CHECK(L.at(i).status_text.empty());
        CHECK(L.frame(i, fi));                       // the new instance runs
        CHECK(L.frame(i, fi));
    };
    auto refused = [&](InstrumentLoader& L, int i) {
        const std::string why = L.at(i).status_text;
        setenv("CALIPER_THROWING_WHERE", "none", 1);
        const int inits = count("throwing.initialize");
        CHECK_FALSE(L.restartable(i));
        CHECK_FALSE(L.restart(i, *fx.host()));
        CHECK(L.at(i).status == InstrumentStatus::Quarantined);
        CHECK(L.at(i).status_text == why);           // unchanged
        CHECK(L.at(i).stale_instance == nullptr);    // abandoned
        CHECK(count("throwing.initialize") == inits);   // nothing launched
        CHECK_FALSE(L.frame(i, fi));
    };

    SUBCASE("exception in frame(): cleanup and destroy, then a fresh instance") {
        InstrumentLoader L(caps, CALIPER_TEST_DATA_ROOT);
        const int i = launch_in(L, "frame");
        REQUIRE(L.launch(i, *fx.host()));
        CHECK_FALSE(L.frame(i, fi));
        CHECK(L.at(i).fault_kind == FaultKind::Exception);
        CHECK(L.at(i).instance == nullptr);          // never called again...
        CHECK(L.at(i).stale_instance != nullptr);    // ...but kept to release
        CHECK(L.restartable(i));
        L.teardown(i);                               // the Home path: no-op
        CHECK(L.at(i).status == InstrumentStatus::Quarantined);
        CHECK(count("throwing.cleanup") == 0);
        restart_ok(L, i);
        CHECK(count("throwing.cleanup") == 1);
        CHECK(count("throwing.destroy") == 1);
        CHECK(count("throwing.initialize") == 2);
    }
    SUBCASE("exception in initialize(): destroy only, then a fresh instance") {
        InstrumentLoader L(caps, CALIPER_TEST_DATA_ROOT);
        const int i = launch_in(L, "initialize");
        CHECK_FALSE(L.launch(i, *fx.host()));
        CHECK(L.at(i).status == InstrumentStatus::Quarantined);
        CHECK(L.at(i).fault_kind == FaultKind::Exception);
        CHECK(L.restartable(i));
        restart_ok(L, i);
        CHECK(count("throwing.cleanup") == 0);       // it never initialized
        CHECK(count("throwing.destroy") == 1);
    }
    SUBCASE("exception thrown by a background job") {
        InstrumentLoader L(caps, CALIPER_TEST_DATA_ROOT);
        const int i = launch_in(L, "job");
        REQUIRE(L.launch(i, *fx.host()));
        CHECK(L.frame(i, fi));                       // submits the job
        REQUIRE(wait_for([&] { return all_finished(js); }, 2000));
        CHECK_FALSE(L.frame(i, fi));                 // quarantined here
        CHECK(L.at(i).fault_kind == FaultKind::Exception);
        CHECK(L.restartable(i));
        js.cancel_all_and_join();                    // the Home path
        restart_ok(L, i);
        CHECK(count("throwing.cleanup") == 1);
        CHECK(count("throwing.destroy") == 1);
    }
    SUBCASE("memory fault in frame(): refused") {
        InstrumentLoader L(caps, CALIPER_TEST_DATA_ROOT);
        const int i = launch_in(L, "frame-fault");
        REQUIRE(L.launch(i, *fx.host()));
        CHECK_FALSE(L.frame(i, fi));
        CHECK(L.at(i).status == InstrumentStatus::Quarantined);
        CHECK(L.at(i).fault_kind == FaultKind::Signal);
        CHECK(names_a_fault(L.at(i).status_text));
        refused(L, i);
        CHECK(count("throwing.cleanup") == 0);       // never touched again
        CHECK(count("throwing.destroy") == 0);
    }
    SUBCASE("memory fault in a background job: refused") {
        InstrumentLoader L(caps, CALIPER_TEST_DATA_ROOT);
        const int i = launch_in(L, "job-fault");
        REQUIRE(L.launch(i, *fx.host()));
        CHECK(L.frame(i, fi));
        REQUIRE(wait_for([&] { return all_finished(js); }, 2000));
        CHECK_FALSE(L.frame(i, fi));
        CHECK(L.at(i).fault_kind == FaultKind::Signal);
        refused(L, i);
    }
    SUBCASE("cleanup() throwing while restarting: quarantined again, destroy still owed") {
        InstrumentLoader L(caps, CALIPER_TEST_DATA_ROOT);
        const int i = launch_in(L, "frame");
        REQUIRE(L.launch(i, *fx.host()));
        CHECK_FALSE(L.frame(i, fi));
        setenv("CALIPER_THROWING_WHERE", "cleanup", 1);
        CHECK_FALSE(L.restart(i, *fx.host()));
        CHECK(L.at(i).status == InstrumentStatus::Quarantined);
        CHECK(L.at(i).status_text.find("crashed while restarting") !=
              std::string::npos);
        CHECK(L.at(i).fault_kind == FaultKind::Exception);
        CHECK(L.at(i).stale_instance != nullptr);
        CHECK(count("throwing.destroy") == 0);
        restart_ok(L, i);                            // destroy only, this time
        CHECK(count("throwing.cleanup") == 1);
        CHECK(count("throwing.destroy") == 1);
    }
    SUBCASE("a loader entry that is not quarantined is not restartable") {
        InstrumentLoader L(caps, CALIPER_TEST_DATA_ROOT);
        const int i = launch_in(L, "none");
        CHECK_FALSE(L.restartable(i));               // Ready
        CHECK_FALSE(L.restart(i, *fx.host()));
        REQUIRE(L.launch(i, *fx.host()));
        CHECK_FALSE(L.restartable(i));               // Active
        CHECK_FALSE(L.restartable(-1));
        CHECK_FALSE(L.restartable(L.count()));
    }
    js.cancel_all_and_join();
    unsetenv("CALIPER_THROWING_WHERE");
    g_test_jobs = nullptr;
}

TEST_CASE("guard: concurrent guarded calls keep the guard armed for each other") {
    if (skip_deliberate_fault()) return;
    // Frame thread and job workers now guard at the same time. Once something
    // has displaced the guard's handlers (doctest around every case, Python's
    // faulthandler for an interpreter's lifetime) the re-arm is shared: the
    // call that finishes first must not restore the displacer while another
    // thread's guarded call is still running.
#ifndef _WIN32
    // Displace it here, so the case does not depend on which ran before it:
    // arm the guard, then install a handler over it. Reaching that handler
    // means a fault went unguarded; it ends the binary with a telling code.
    (void)guarded_call([] {});
    struct sigaction displacer {}, saved_segv {}, saved_bus {};
    displacer.sa_handler = [](int) { _exit(97); };
    sigemptyset(&displacer.sa_mask);
    sigaction(SIGSEGV, &displacer, &saved_segv);
    sigaction(SIGBUS, &displacer, &saved_bus);
#endif
    std::atomic<bool> b_in{false}, a_in{false}, b_done{false};
    std::thread b([&] {
        (void)guarded_call([&] {
            b_in.store(true);
            while (!a_in.load()) std::this_thread::yield();
        });
        b_done.store(true);                          // B's guard has exited
    });
    REQUIRE(wait_for([&] { return b_in.load(); }, 2000));
    auto r = guarded_call([&] {
        a_in.store(true);
        while (!b_done.load()) std::this_thread::yield();
        volatile int* p = nullptr;
        *p = 1;                                      // A faults after B left
    });
    b.join();
#ifndef _WIN32
    sigaction(SIGSEGV, &saved_segv, nullptr);
    sigaction(SIGBUS, &saved_bus, nullptr);
#endif
    CHECK_FALSE(r.ok);
    CHECK(names_a_fault(r.fault));
}

#ifndef _WIN32
TEST_CASE("guard: a fault outside any guarded region still terminates") {
    if (skip_deliberate_fault()) return;
    // Install-once must not swallow unguarded faults. A forked child arms the
    // guard with an ok call, then faults OUTSIDE guarded_call: whatever
    // disposition is in effect (the guard chaining to the default, or — under
    // doctest, whose own per-case handler is primary — that handler) must end
    // the child BY THE SIGNAL: not an exit code (swallowed), not a timeout
    // (looping). The child's stdio goes to /dev/null so the harness's own
    // crash report from inside it does not masquerade as ours.
    pid_t pid = fork();
    REQUIRE(pid >= 0);
    if (pid == 0) {
        if (FILE* sink = std::fopen("/dev/null", "w")) {
            dup2(fileno(sink), 1);
            dup2(fileno(sink), 2);
        }
        (void)guarded_call([] {});
        volatile int* p = nullptr;
        *p = 1;
        _exit(0);                                      // not reached
    }
    int status = 0;
    REQUIRE(waitpid(pid, &status, 0) == pid);
    CHECK(WIFSIGNALED(status));
    CHECK(expected_termination_signal(status));
}

TEST_CASE("guard: a host-internal job that faults still takes the process down") {
    if (skip_deliberate_fault()) return;
    // JobSystem::submit() is the host's own path and stays unguarded on
    // purpose: a host bug must fail loudly, not become a failed job. A forked
    // child arms the guard (so its handlers are in place and chaining), then
    // faults in an unguarded job; it must die BY THE SIGNAL. Exit code 3 would
    // mean the fault was swallowed into a failed job. Bounded wait: a hung
    // child is killed and reported, never waited on forever.
    pid_t pid = fork();
    REQUIRE(pid >= 0);
    if (pid == 0) {
        if (FILE* sink = std::fopen("/dev/null", "w")) {
            dup2(fileno(sink), 1);
            dup2(fileno(sink), 2);
        }
        (void)guarded_call([] {});
        JobSystem js;
        uint64_t id = js.submit("host-internal", [](void*, const CaliperJobControl*) {
            volatile int* p = nullptr;
            *p = 1;
        }, nullptr);
        (void)wait_for([&] { return !js.is_running(id); }, 5000);
        _exit(js.failed(id) ? 3 : 0);                // not reached
    }
    int status = 0;
    pid_t got = 0;
    const bool exited = wait_for([&] {
        got = waitpid(pid, &status, WNOHANG);
        return got == pid;
    }, 20000);
    if (!exited) { kill(pid, SIGKILL); waitpid(pid, &status, 0); }
    REQUIRE(exited);
    CHECK(WIFSIGNALED(status));
    CHECK(expected_termination_signal(status));
}
#endif

TEST_CASE("loader: a configured process host never falls back to the app process") {
    InstrumentLoader loader({4, "0.6.0", {}}, CALIPER_TEST_DATA_ROOT);
    loader.set_process_factory([](InstrumentEntry&) -> std::unique_ptr<caliper_surface::Session> { return nullptr; });
    loader.scan(CALIPER_TEST_FIXTURES_DIR);
    const int instrument = loader.find("ai.caliperapp.test.throwing");
    REQUIRE(instrument >= 0);
    CHECK_FALSE(loader.launch(instrument, {}));
    CHECK(loader.at(instrument).status == InstrumentStatus::Failed);
    CHECK(loader.at(instrument).status_text == "Could not create an instrument process.");
    CHECK(loader.at(instrument).handle == nullptr);
    CHECK(loader.at(instrument).instance == nullptr);
}

TEST_CASE("loader: Stop reaches a closing child after the workspace changes") {
    struct StalledCleanup final : caliper_surface::Session {
        void poll(InstrumentEntry& entry) override {
            if (exited) entry.status = InstrumentStatus::Ready;
        }
        void draw(InstrumentEntry&, const CaliperFrameInfo&) override {}
        void close_page() override { closing = true; }
        bool stop(InstrumentEntry&) override {
            if (exited) return false;
            stopped = true;
            return true;
        }
        bool reaped() override { return exited && services_closed; }
        bool waiting() const override { return false; }
        bool captures_escape() const override { return false; }
        bool closing = false, stopped = false, exited = false, services_closed = true;
    };
    InstrumentLoader loader({4, "0.6.0", {}}, CALIPER_TEST_DATA_ROOT);
    StalledCleanup* child = nullptr;
    loader.set_process_factory([&](InstrumentEntry&) {
        auto session = std::make_unique<StalledCleanup>();
        child = session.get();
        return session;
    });
    const std::string id = "ai.caliperapp.test.throwing";
    loader.scan(CALIPER_TEST_FIXTURES_DIR);
    int active = loader.find(id);
    REQUIRE(loader.launch(active, {}));
    SUBCASE("Stop refuses a child that exited while its app services close") {
        child->exited = true;
        child->services_closed = false;
        CHECK_FALSE(loader.stop_process(id));
        CHECK_FALSE(child->stopped);
        child->services_closed = true;
    }
    SUBCASE("a saved copy becomes available after the child exits") {
        if (!blueprint_runtime_available()) return;
        const auto workspace = caliper_test::unique_temp_path("caliper-process-catalog");
        const auto folder = workspace / "instruments" / "saved";
        std::filesystem::create_directories(folder);
        std::ofstream(folder / "saved.caliper.toml")
            << "[instrument]\nid=\"" << id << "\"\nname=\"A saved copy\"\nversion=\"1.0.0\"\n"
               "kind=\"blueprint\"\nblueprint=\"saved.blueprint.toml\"\n";
        std::ofstream(folder / "saved.blueprint.toml") << "caliper_blueprint = " << blueprint_format_version() << "\n";
        loader.set_workspace(workspace.string());
        REQUIRE(loader.rescan_workspace(&active) == 1);
        REQUIRE(loader.find(id) == active);
        REQUIRE(loader.at(active).process.get() == child);
        loader.teardown(active);
        REQUIRE(loader.rescan_workspace() == 1);
        REQUIRE(loader.stop_process(id));
        CHECK(child->stopped);
        child->exited = true;
        loader.poll_processes();
        REQUIRE(loader.find(id) >= 0);
        CHECK(loader.in_workspace(loader.find(id)));
        std::filesystem::remove_all(workspace);
    }
    SUBCASE("the next workspace has no copy of the instrument") {
        loader.close_all();
        loader.set_workspace("next-workspace");
        REQUIRE(loader.find(id) < 0);
        REQUIRE(loader.close_processes_for_quit());
        REQUIRE(loader.stop_process(id));
        CHECK(child->closing);
        CHECK(child->stopped);
        CHECK(loader.close_processes_for_quit());
        child->exited = true;
        CHECK_FALSE(loader.close_processes_for_quit());
        CHECK_FALSE(loader.stop_process(id));
    }
}

TEST_CASE("loader: launch_library and instruments_json honor restartable across process-fault reap") {
    struct DelayedReapSession final : caliper_surface::Session {
        void poll(InstrumentEntry& entry) override {
            if (trigger_fault && entry.status == InstrumentStatus::Active) {
                trigger_fault = false;
                entry.status = InstrumentStatus::Quarantined;
                entry.process_fault = true;
                entry.status_text = "crashed in frame(): simulated fault";
            }
        }
        void draw(InstrumentEntry&, const CaliperFrameInfo&) override {}
        bool reaped() override { return exited && services_closed; }
        void close_page() override { page_closed = true; }
        bool stop(InstrumentEntry&) override { return false; }
        bool waiting() const override { return waiting_for_frame; }
        bool captures_escape() const override { return false; }

        bool trigger_fault = false;
        bool exited = false;
        bool services_closed = false;
        bool page_closed = false;
        bool waiting_for_frame = true;
    };

    const std::string id = "ai.caliperapp.test.throwing";
    InstrumentLoader loader({4, "0.6.0", {}}, CALIPER_TEST_DATA_ROOT);
    DelayedReapSession* current = nullptr;
    int launches = 0;
    loader.set_process_factory([&](InstrumentEntry&) {
        auto session = std::make_unique<DelayedReapSession>();
        current = session.get();
        ++launches;
        return session;
    });
    loader.scan(CALIPER_TEST_FIXTURES_DIR);
    const int idx = loader.find(id);
    REQUIRE(idx >= 0);

    auto inspect = [&](std::string* status, bool* restartable) {
        const std::string text = instruments_json(loader);
        caliper_net::Json parsed;
        std::string err;
        REQUIRE_MESSAGE(caliper_net::Json::parse(text.data(), text.size(), &parsed, &err), err);
        const caliper_net::Json* list = parsed.find("instruments");
        REQUIRE(list);
        for (const caliper_net::Json& item : list->items()) {
            if (item.find("id")->as_string() != id) continue;
            REQUIRE(item.find("status"));
            REQUIRE(item.find("restartable"));
            REQUIRE(item.find("restartable")->is_bool());
            *status = item.find("status")->as_string();
            *restartable = item.find("restartable")->as_bool();
            return;
        }
        FAIL("instrument entry missing from instruments_json");
    };

    std::string status;
    bool restartable = true;
    inspect(&status, &restartable);
    CHECK(status == "READY");
    CHECK_FALSE(restartable);

    int open_page_calls = 0;
    const auto open_page = [&] {
        ++open_page_calls;
        return loader.launch(idx, {});
    };

    const LaunchOutcome first = launch_library(loader.at(idx), false, open_page);
    REQUIRE(first.status == 200);
    CHECK(open_page_calls == 1);
    CHECK(launches == 1);
    REQUIRE(current != nullptr);

    inspect(&status, &restartable);
    CHECK(status == "PENDING");
    CHECK_FALSE(restartable);

    // Fault the process while neither child exit nor service completion has finished.
    current->trigger_fault = true;
    loader.poll_processes();
    REQUIRE(loader.at(idx).status == InstrumentStatus::Quarantined);
    REQUIRE(loader.at(idx).process_fault);
    CHECK(current->page_closed);
    CHECK_FALSE(loader.restartable(idx));

    inspect(&status, &restartable);
    CHECK(status == "QUARANTINED");
    CHECK_FALSE(restartable);

    const LaunchOutcome while_running = launch_library(loader.at(idx), false, open_page);
    CHECK(while_running.status == 409);
    CHECK(while_running.code == caliper_codes::kAppLaunchRefused);
    CHECK(while_running.body ==
          id + " cannot be launched (QUARANTINED): The previous instrument process is still closing.");
    CHECK(open_page_calls == 1);
    CHECK(launches == 1);

    // Child exit alone is not enough while app service workers are still closing.
    current->exited = true;
    loader.poll_processes();
    CHECK(loader.at(idx).process != nullptr);
    CHECK_FALSE(loader.restartable(idx));

    inspect(&status, &restartable);
    CHECK(status == "QUARANTINED");
    CHECK_FALSE(restartable);

    const LaunchOutcome while_services_closing = launch_library(loader.at(idx), false, open_page);
    CHECK(while_services_closing.status == 409);
    CHECK(while_services_closing.code == caliper_codes::kAppLaunchRefused);
    CHECK(while_services_closing.body ==
          id + " cannot be launched (QUARANTINED): The previous instrument process is still closing.");
    CHECK(open_page_calls == 1);
    CHECK(launches == 1);

    SUBCASE("relaunch succeeds after reap and poll_processes") {
        current->services_closed = true;
        loader.poll_processes();
        CHECK(loader.at(idx).process == nullptr);
        CHECK(loader.restartable(idx));

        inspect(&status, &restartable);
        CHECK(status == "QUARANTINED");
        CHECK(restartable);

        const LaunchOutcome relaunch = launch_library(loader.at(idx), false, open_page);
        REQUIRE_MESSAGE(relaunch.status == 200, relaunch.body);
        CHECK(relaunch.code.empty());
        CHECK(open_page_calls == 2);
        CHECK(launches == 2);
        CHECK(loader.at(idx).status == InstrumentStatus::Active);
        CHECK_FALSE(loader.at(idx).process_fault);

        caliper_net::Json reply;
        std::string err;
        REQUIRE_MESSAGE(caliper_net::Json::parse(relaunch.body.data(), relaunch.body.size(), &reply, &err), err);
        CHECK(reply.find("id")->as_string() == id);
        CHECK(reply.find("status")->as_string() == "PENDING");
        CHECK_FALSE(reply.find("already_open")->as_bool());
    }

    SUBCASE("relaunch succeeds as soon as reaped() is true before poll_processes resets process") {
        current->services_closed = true;
        CHECK(loader.at(idx).process != nullptr);
        CHECK(loader.restartable(idx));

        inspect(&status, &restartable);
        CHECK(status == "QUARANTINED");
        CHECK(restartable);

        const LaunchOutcome relaunch = launch_library(loader.at(idx), false, open_page);
        REQUIRE_MESSAGE(relaunch.status == 200, relaunch.body);
        CHECK(open_page_calls == 2);
        CHECK(launches == 2);
        CHECK(loader.at(idx).status == InstrumentStatus::Active);
        CHECK_FALSE(loader.at(idx).process_fault);

        caliper_net::Json reply;
        std::string err;
        REQUIRE_MESSAGE(caliper_net::Json::parse(relaunch.body.data(), relaunch.body.size(), &reply, &err), err);
        CHECK(reply.find("status")->as_string() == "PENDING");
    }
}

TEST_CASE("loader: launch_library refuses non-process-fault quarantine without calling open_page") {
    InstrumentLoader loader({4, "0.6.0", {}}, CALIPER_TEST_DATA_ROOT);
    loader.scan(CALIPER_TEST_FIXTURES_DIR);
    const int idx = loader.find("ai.caliperapp.test.throwing");
    REQUIRE(idx >= 0);

    InstrumentEntry& entry = loader.at(idx);
    entry.status = InstrumentStatus::Quarantined;
    entry.process_fault = false;
    entry.fault_kind = FaultKind::Exception;
    entry.status_text = "crashed in frame(): C++ exception: boom";

    caliper_net::Json parsed;
    std::string err;
    const std::string text = instruments_json(loader);
    REQUIRE_MESSAGE(caliper_net::Json::parse(text.data(), text.size(), &parsed, &err), err);
    bool saw_entry = false;
    for (const caliper_net::Json& item : parsed.find("instruments")->items()) {
        if (item.find("id")->as_string() != "ai.caliperapp.test.throwing") continue;
        saw_entry = true;
        CHECK(item.find("status")->as_string() == "QUARANTINED");
        CHECK(item.find("restartable")->as_bool());
    }
    REQUIRE(saw_entry);

    int open_page_calls = 0;
    const LaunchOutcome refused = launch_library(entry, false, [&] {
        ++open_page_calls;
        return true;
    });
    CHECK(open_page_calls == 0);
    CHECK(refused.status == 409);
    CHECK(refused.code == caliper_codes::kAppLaunchRefused);
    CHECK(refused.body == "ai.caliperapp.test.throwing cannot be launched (QUARANTINED): "
                          "crashed in frame(): C++ exception: boom");

    entry.fault_kind = FaultKind::Signal;
    const std::string sig_text = instruments_json(loader);
    REQUIRE_MESSAGE(caliper_net::Json::parse(sig_text.data(), sig_text.size(), &parsed, &err), err);
    for (const caliper_net::Json& item : parsed.find("instruments")->items()) {
        if (item.find("id")->as_string() != "ai.caliperapp.test.throwing") continue;
        CHECK_FALSE(item.find("restartable")->as_bool());
    }
}
