# Trust Model

Caliper App runs library instruments **in-process**. An instrument with a library is a shared library that the app loads with `dlopen` and calls directly. This design gives raw performance and an interface where instruments program ImGui and ImPlot directly.

```mermaid
flowchart LR
    manifest[Manifest check] -->|fails| refused[REFUSED]
    manifest -->|passes| load[dlopen]
    load -->|each call| guard[Crash guard]
    guard -->|no fault| run[Instrument runs]
    guard -->|fault caught| quarantine[QUARANTINED]
```

Caliper App checks the manifest before it loads an instrument, wraps every instrument call in a crash guard, and quarantines an instrument that faults.

An instrument with a library runs with the privileges of the app and in its address space. Thus **in-process instruments are trusted code.** Caliper App limits the harm when that trust is wrong, but it does not sandbox instruments. Instruments never run out of process. An instrument written as a blueprint is the exception, because it has no code. See [Blueprint-Based Instruments](#blueprint-based-instruments).

## Pre-Flight Checks

The first line of defense runs before any instrument code does. Each instrument ships a manifest (`<stem>.caliper.toml`) that declares the Instrument ABI epoch of its build, the minimum host version, and the services it requires. Caliper App checks the manifest **before the `dlopen`**. An instrument built for another Instrument ABI epoch, or one that needs a service the app cannot supply, never loads. The landing screen lists it as `REFUSED`, and the Inspector gives the reason (`Built for ABI epoch 3; this host speaks 4 — check for an instrument update.`). Thus a wrong-build instrument gives a clear message and not a loader crash.

Two more checks back up the manifest. The instrument `id` names its data folder, so the parser and the loader both accept only path-safe ids (`[a-z0-9.-]`, see [Manifest](manifest.md)). An id such as `../../x` cannot reach outside the data root. After the `dlopen`, the loader checks the services in the list of the binary against the app. Thus a manifest that under-declares cannot start an instrument that calls a missing service.

## Guarded Instrument Calls

A manifest cannot catch a null dereference in the frame code of an instrument. Thus Caliper App wraps every call into an instrument in a crash guard. The guard covers construction, `frame()` and teardown. The guard has one form for each kind of fault:

- **POSIX (macOS, Linux):** A signal trampoline. The first guarded call installs handlers for `SIGSEGV`, `SIGBUS`, `SIGFPE` and `SIGILL`, once for the whole process. Before each call, the guard records a jump target with `sigsetjmp`. If the instrument faults, the handler uses `siglongjmp` to leave the instrument call, and the guard returns a failure that names the signal (for example `SIGSEGV (invalid memory access)`). The handler runs on a per-thread alternate signal stack, so it also contains a **stack overflow**. The jump state is per thread, so guarded calls on different threads do not interfere.
- **C++ exceptions:** The guard catches an exception that escapes an instrument entry point and treats it like a signal. It reports `C++ exception: <what()>`, or `C++ exception (non-std type)` for a type not derived from `std::exception`. Instruments built with the `CALIPER_INSTRUMENT` macro already catch exceptions at the Instrument ABI boundary. The guard catches what a hand-written instrument lets through.
- **Windows:** The instrument call sits inside a `__try/__except (EXCEPTION_EXECUTE_HANDLER)` frame. The guard reports a hardware exception by its exception code, and it reports a C++ exception by name from a frame beside it. Under `/EHsc`, MSVC may report a C++ throw by its SEH code `0xE06D7363` and not by name. The app still quarantines it as a signal, thus it offers no restart.

The guard does not contain a fault outside a guarded region or on a thread that never guards. It restores the handler that it replaced and re-raises, so the fault reaches the default action or the crash reporter of a Caliper C++ view part host. If another library replaces the handlers later (a test harness, or Python `faulthandler`), the guard re-arms them around each instrument call and passes other faults to that library. It then prints one line on stderr: `[guard] another library replaced the SIGSEGV handler; re-arming the guard around each instrument call`.

Caliper App also wraps every job that an instrument submits through `caliper.jobs.v1`. See [Guarded Jobs](#guarded-jobs).

## Fault Quarantine

When the guard catches a fault, Caliper App does not retry the call. It **quarantines** the instrument and returns to the landing screen. There the row of the instrument reads `QUARANTINED` and the Inspector names the fault. The app never calls the faulted instance again. The app stays interactive, and the failure stays in the one instrument that caused it.

What brings the instrument back depends on the fault:

- **A C++ exception.** The stack unwound normally and every destructor ran, so the process is unharmed. The loader keeps the instance, uncalled, and the Inspector offers `⌘R Restart`. This releases the old instance (a guarded `cleanup()` if its `initialize()` succeeded, then `destroy()`) and starts a fresh one in the same process.
- **A signal.** The jump skipped every destructor, and the instrument may have corrupted memory that a fresh instance would inherit. Caliper App abandons the instance with no `cleanup` or `destroy`, and the Inspector says `restart Caliper to reload`. Nothing of that instrument runs again until the app restarts.

### UI Unwinding

An instrument draws into the ImGui, ImPlot, and ImPlot3D contexts of Caliper App. A fault in the middle of `frame()` or `initialize()` can leave windows, tab bars, style pushes and an open plot behind. The app records the UI stack sizes before each instrument frame and launch. After a failed call, it unwinds to those sizes with the error recovery of ImGui, pops the style and colormap pushes of the plot libraries, and drops any half-built plot. It does this before it draws anything else. One stderr line reports the result, for example `[ui] unwound after an instrument fault: Missing End() x2, Missing PopStyleColor(), ImPlot: missing EndPlot()`, and nothing asserts. This is best effort. A fault *inside* an ImGui call can leave the state of that call half-written.

## Best-Effort Containment

The crash guard is **best-effort containment, not isolation.** When a signal fires, the instrument already ran arbitrary code in the address space of Caliper App. It can corrupt the shared heap, leave a lock held, or overwrite memory that the app needs. `siglongjmp` runs no C++ destructors, so anything the instrument owned leaks or stays half-torn-down. For this reason Caliper App never resumes a quarantined instance. After a signal, it treats its own memory as suspect and asks for an app restart. A C++ exception runs destructors, so an in-process restart is reasonable after one, but it always makes a fresh instance.

Real isolation needs an address-space boundary, which means running instruments out of process. Caliper does not do this.

### Quarantined Library Retention

Caliper App never closes the library of a quarantined instrument with `dlclose` (or `FreeLibrary` on Windows). Closing an image runs its static destructors, and this can cause a second fault or a hang in an image that just faulted. Leaking the mapped library costs a little address space and nothing else. At shutdown, the app also leaves every instrument library mapped, because large dependencies such as libtorch are not safe to unload.

## Frame Watchdog

The crash guard catches instruments that fault. The watchdog catches instruments that misbehave. Caliper App calls the `frame()` of each instrument once per frame. Thus a `frame()` that does heavy work blocks the UI thread, and the window cannot respond. The watchdog times each `frame()`. When a `frame()` exceeds the budget (about 250 ms) for three consecutive frames, the watchdog puts the note `slow: long work belongs in background jobs` in the instrument bar at the top of its page. The note points long work to `caliper.jobs` and away from the frame loop. The flag **latches**. It stays until the instrument relaunches, and a later fast frame does *not* clear it, so the evidence of a stall does not scroll away. The instrument continues to run, and the app tears nothing down.

## Guarded Jobs

The worker threads get the same protection as the frame thread. Caliper App runs every job function submitted through `caliper.jobs.v1` inside the crash guard, on its worker thread. A null dereference, a bad tensor operation or an escaping exception inside a job fails that job with the reason of the guard (`failed: SIGSEGV (invalid memory access)` in the jobs tray and on stderr). The app continues.

A failed job also quarantines the instrument that submitted it, when Caliper App can identify the submitter. The app tracks the submitter by thread. Around each call into an instrument, the loader marks that instrument as the owner of any job submitted during the call, and a job passes its owner on to the jobs that it submits. When an owned job faults, the loader quarantines the instrument before it calls the instrument again, at the next `frame()` or at teardown. The status reads `crashed in background job "train": SIGSEGV (invalid memory access)`. A job that a thread of the instrument itself submits has no owner. That job fails, and the instrument keeps running.

As with `frame()`, a job that threw leaves its instrument restartable with `⌘R Restart`, and a job that took a signal does not. The jobs tray shows the job as `FAILED` with its reason until you clear finished jobs. Activity logs a `job failed` row before the `quarantined` row of the instrument.

The limits of best-effort containment apply with more force on a worker. A lock that a job held when it took a signal stays held. A bad pointer passed to a host service that reads instrument memory under its own lock leaves that lock held too. These services are `metrics.v1` `histogram` and `image`, `artifacts.v1` `put`, `feed.v1` reads and `log.v1`. The next user of the service blocks, and a crash becomes a hang. Other hosts, such as the fixture host or a Caliper C++ view part host, may run jobs with no guard at all. Thus follow these rules:

- Keep job code as careful as any code that runs without protection.
- Poll `cancelled()`, thus Caliper App can stop the job within the ≤ 100 ms contract. Home and quit wait at most 5 s, then detach the worker.
- Make the object that you pass as `user` outlive the job. Cancel it and wait for it, with a bound, in `on_cleanup`.

Real isolation for worker code needs an out-of-process boundary, which Caliper does not provide.

## Blueprint-Based Instruments

An [instrument written as a blueprint](manifest.md#blueprint-based-instruments) is a folder with a manifest and a blueprint. The blueprint is a text file of sources, panels, controls, state and a layout. The folder has no library. The loader lists the instrument and never maps or executes anything for it. There is no `dlopen`, no descriptor call and no instrument entry point. Thus the crash guard and the frame watchdog have nothing to guard, and Caliper App never quarantines an instrument written as a blueprint. The app draws it as a page with its own code, from the data that the blueprint names.

The loader checks that the data stays in place and stays small. The manifest names the blueprint by a plain file name, so the blueprint is a file in the folder of the instrument. It must be a regular file and not a symbolic link, wherever the link points. It may hold at most 512 KiB. The loader reads only the first lines of the blueprint, for its format version, when it lists the instrument. The blueprint library of the builder parses and validates the whole blueprint, and it bounds its own work on hostile text.

A person may receive a workspace from anyone, so the loader treats the `instruments/` folder of the open workspace as data too. The loader refuses the manifest of a library instrument there and never opens its library. It reads every manifest there with a size bound of 64 KiB and a bound on its dotted keys before it parses the manifest. A library instrument runs only from the folders that a person installs into or names for development.

## Supply Chain and Data

The loader trusts the files in the folders it scans. These points apply:

- **Digests.** The artifact store ([`caliper.artifacts.v1`](services/caliper-artifacts-v1.md)) keys every stored file by its sha256 digest. Identical bytes are stored once, and a file is always found by its content.
- **Signing is undecided.** The loader does not check a signature on an instrument. The signing of third-party instruments is an open question.
- **Data folders are a convention.** Each instrument gets its own data folder, `data/<id>/` under the app-data root, but nothing enforces it. A library instrument runs in the Caliper App process with the file permissions of the app. It can read any file that the app can read. The restriction on the id (`[a-z0-9.-]`) only keeps the folder name a single, safe path component.
- **No sandbox.** Everything on this page that sounds like a boundary is containment of faults, not protection against a hostile instrument. Load only instruments that you trust.
