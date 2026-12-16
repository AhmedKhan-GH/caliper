# caliper.jobs.v1

Service id `caliper.jobs.v1` provides background compute with progress and cancel.

## Types

<!-- c-api types sdk/include/caliper/services/jobs_v1.h CaliperJobControl CaliperJobFn level=3 -->

## Calls

<!-- c-api calls sdk/include/caliper/services/jobs_v1.h CaliperJobsV1 -->

## Ids

<!-- c-api ids sdk/include/caliper/services/jobs_v1.h -->

## Semantics

**Threading.** Job functions do not run on the frame thread. You call `submit(label, fn, user)` from `on_frame` or from any other place, and Caliper App runs `fn` on a **host worker thread**. Your frame stays fluid while the work runs. Job functions are **trusted code**. The app runs each one under its crash guard, the same best-effort containment it uses for `frame()` (see [Trust Model](../trust-model.md)). The guard is not a sandbox, and other hosts, such as the fixture host or a Caliper C++ view part host, can run jobs with no guard at all. Keep job code disciplined.

**A job that faults or throws fails.** Under Caliper App, a signal (`SIGSEGV`, `SIGBUS`, `SIGFPE`, or `SIGILL`, which includes a stack overflow) ends only that job. A C++ exception that escapes `fn` also ends only that job. Then `is_running` returns `false` and `progress_of` keeps the last reported value. The jobs tray marks the job `FAILED` with the reason and keeps it there, across Home, until you clear finished jobs. Activity logs a `job failed` row, and the app prints one line on stderr:

```
[jobs] job #3 "train" failed: SIGSEGV (invalid memory access)
[jobs] job #4 "load" failed: C++ exception: file not found
```

`jobs.v1` has no entry that reports failure, so a failed job looks like a finished job to an instrument. To tell them apart, have `fn` set a flag as its last statement and read that flag.

**Quarantine.** When Caliper App knows which instrument submitted a job, a fault or exception in the job quarantines that instrument. This matches a fault in `frame()`:

| Job submitted from | On a fault or exception |
|---|---|
| an instrument entry point (`create`, `initialize`, `frame`, `cleanup`, `destroy`), or another job submitted from one | The job fails, and the app quarantines the instrument before its next `frame()` call or teardown. Its status reads `crashed in background job "{label}": {fault}` (see [Refusal Messages](../../reference/refusal-messages.md#quarantined-messages)). A job that threw leaves the instrument restartable with **Restart** (⌘R). A job that took a signal needs an app restart. |
| a thread the instrument started itself | The job fails. The instrument keeps running. |
| a Caliper C++ view part caller, through `caliper_core_get_service` | The job fails. No instrument is quarantined. |

A `frame()` that already runs when its job faults finishes before the quarantine takes effect. Every shipped instrument submits from `initialize()` or `frame()`. Thus the app attributes all of their jobs.

!!! warning "Containment, not isolation"
    After a signal, the guard leaves the job's stack with `siglongjmp`, so no destructors run. A lock that the job held stays held, and other instrument threads that wait on it block. A host service can hold its own lock while it reads instrument memory (`metrics.v1` `histogram` and `image`, `artifacts.v1` `put`, `feed.v1` reads and `log.v1`). If you pass a bad pointer to such a service, it faults with that lock held, and the next user of the service blocks. After a fault the process is suspect. Quarantine lets you see the failure and restart. Do not rely on it for safety.

**Cooperative Cancellation.** `request_cancel(job)` sets a flag. The job must poll `ctl->cancelled(ctl)` and return after its cleanup. The Jobs tray shows **Stop requested.** until the worker exits. If the job observes cancellation without a complete result, the final message reads **Stopped.** A complete result keeps its message. A real failure keeps its reason.

**Job State Lifetime.** `submit` takes a raw `void* user`. Keep that object alive until the worker and its thread cleanup finish. An instrument must cancel and await any threads that it owns before `on_cleanup` returns.

**Ordered Shutdown.** Home, workspace changes, and quit request cancellation for all background jobs. Caliper closes submissions before cancellation and joins every worker before it destroys instrument state or closes stores. A slow worker does not fail or detach because time passes. The desktop shows **Waiting for background jobs to finish.** and **Stop** in its status bar at once.

The load bar replaces the instrument view until cleanup ends. The app continues to draw and process window events and instrument service replies. Stop requests cancellation for the actual jobs. The original action completes before another action starts.

Each pending instrument keeps its own Stop control until its process and app services finish. A close request during the wait returns to the normal save decision after the transition.

The embed API and `caliper shot` also join workers before teardown. Their synchronous calls return after the join. A later instrument can submit jobs after the old instrument ends. The instrument child retains final job views until its service channel publishes them, and keeps the service channel and renderer through cleanup.

**Finished workers.** The app joins the thread of a finished job on the next `submit` or the next frame. Thus a long session of short jobs does not accumulate threads. The job stays in the full list of the jobs tray (`+N more`) until you clear it. The strip of the tray counts the job as finished while the strip is open.

**Ids.** `submit` returns a job id. The id `0` is never valid and means the submission failed, for example because a headless host does not provide the service. `is_running` and `progress_of` return `false` and `0` for an unknown or finished id.

[MNIST Example](../mnist-example.md#background-training) (`examples/mnist/`) submits a background training job, polls `cancelled()`, publishes state under a mutex, and waits in teardown as described above.

## Instrument Process

The instrument host starts each job on a local worker thread. The job reports progress and checks for cancellation on that thread. The app shows its label, progress, and state in the Jobs tray. A cancel request from the tray reaches the worker on its next status update.

The app evicts the oldest finished remote job when the tray reaches its remote job limit. If all entries are active, the child retries new active jobs when space becomes available.
