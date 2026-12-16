# Trust Model

Caliper App on macOS runs every library instrument in a separate `caliper-instrument-host` process. This rule also applies to `caliper dev`. Each host loads one library with `dlopen` and calls it directly. The instrument host owns the instrument UI contexts, jobs, and Metal device. Caliper App owns the metrics, artifact, data, and feed stores.

```mermaid
flowchart LR
    manifest[Manifest check] -->|fails| refused[REFUSED]
    manifest -->|passes| process[Instrument host process]
    process --> load[dlopen]
    load -->|each call| guard[Crash guard]
    guard -->|no fault| run[Instrument runs]
    guard -->|fault caught| quarantine[QUARANTINED]
```

Caliper App checks the manifest before it starts the instrument host. The instrument host wraps every instrument call in a crash guard. A host exit quarantines the instrument in the app.

An instrument library remains trusted code. Its process has the privileges of the person who runs Caliper App. The process boundary protects the app address space, but it does not sandbox the instrument. An instrument written as a blueprint has no library and stays in the app process. See [Blueprint-Based Instruments](#blueprint-based-instruments).

`caliper shot`, Caliper App on Windows, and embed hosts load libraries in their own processes. The crash guard remains their fault boundary. The fixture host also uses in-process loading.

## Pre-Flight Checks

The first line of defense runs before any instrument code does. Each instrument ships a manifest (`<stem>.caliper.toml`) that declares the Instrument ABI epoch of its build, the minimum host version, and the services it requires. Caliper App checks the manifest before the `dlopen`. An instrument built for another Instrument ABI epoch, or one that needs a service the instrument host cannot supply, never loads. The landing screen lists it as `REFUSED`, and the Inspector gives the reason.

The macOS app serves every published service to the instrument host. An unknown required service returns `app.instrument_process_service`. The message names the service. [Refusal Messages](../reference/refusal-messages.md) gives the remedy.

Two more checks back up the manifest. The instrument `id` names its data folder, so the parser and the loader both accept only path-safe ids (`[a-z0-9.-]`, see [Manifest](manifest.md)). An id such as `../../x` cannot reach outside the data root. After the `dlopen`, the loader checks the services in the list of the binary against the instrument host. Thus a manifest that under-declares cannot start an instrument that calls a missing service.

## Fault Quarantine

On macOS, a signal or escaping exception faults the instrument host. The instrument host reports the reason and exits. Caliper App marks the instrument `QUARANTINED` and shows the fault card in the Inspector. The app process stays interactive.

Click **Restart** or press ⌘R to start a new host after a process fault. The new host loads the library from disk. You can replace the library with a new build before Restart. An app restart is not necessary.

A host that sends no frame does not block the app. The page shows **Stop** after a delay, and the app continues to accept commands. Caliper App has no automatic kill timer. Home and quit let the instrument host run cleanup. The Inspector offers Stop if cleanup stalls.

## Guarded Instrument Calls

A manifest cannot catch a null dereference in the frame code of an instrument. Thus each in-process loader wraps every call into an instrument in a crash guard. On macOS, this loader belongs to the instrument host. The guard covers construction, `frame()`, jobs, and teardown. The guard has one form for each kind of fault:

- **POSIX (macOS, Linux):** A signal trampoline. The first guarded call installs handlers for `SIGSEGV`, `SIGBUS`, `SIGFPE` and `SIGILL`, once for the whole process. Before each call, the guard records a jump target with `sigsetjmp`. If the instrument faults, the handler uses `siglongjmp` to leave the instrument call, and the guard returns a failure that names the signal. The handler runs on a per-thread alternate signal stack, so it also contains a **stack overflow**. The jump state is per thread, so guarded calls on different threads do not interfere.
- **C++ exceptions:** The guard catches an exception that escapes an instrument entry point and treats it like a signal. It reports `C++ exception: <what()>`, or `C++ exception (non-std type)` for a type not derived from `std::exception`. Instruments built with the `CALIPER_INSTRUMENT` macro already catch exceptions at the Instrument ABI boundary. The guard catches what a hand-written instrument lets through.
- **Windows:** The instrument call sits inside a `__try/__except (EXCEPTION_EXECUTE_HANDLER)` frame. The guard reports a hardware exception by its exception code, and it reports a C++ exception by name from a frame beside it. Under `/EHsc`, MSVC may report a C++ throw by its SEH code `0xE06D7363` and not by name. The app still quarantines it as a signal, thus it offers no in-process restart.

The guard does not contain a fault outside a guarded region or on a thread that never guards. It restores the handler that it replaced and re-raises, so the fault reaches the default action or the crash reporter of a Caliper C++ view part host. If another library replaces the handlers later, the guard re-arms them around each instrument call and passes other faults to that library. It then prints one line on stderr.

## Best-Effort Containment

`caliper shot`, Windows, and embed hosts keep the faulted library in their own process. When the guard catches a fault, the instrument host does not retry the call. It quarantines the instrument and never calls the faulted instance again.

What brings the instrument back depends on the fault:

- **A C++ exception.** The stack unwound normally and every destructor ran, so the process is unharmed. The loader keeps the instance, uncalled, and offers Restart where the instrument host has that control. Restart releases the old instance and starts a fresh one in the same process.
- **A signal.** The jump skipped every destructor, and the instrument may have corrupted process memory. The instrument host abandons the instance with no `cleanup` or `destroy`. Nothing of that instrument runs again until the instrument host restarts.

These in-process restart rules do not apply to the macOS app. Its Restart action always starts a new process.

### UI Unwinding

An in-process instrument draws into the ImGui, ImPlot, and ImPlot3D contexts of its host. A fault in the middle of `frame()` or `initialize()` can leave windows, tab bars, style pushes and an open plot behind. The instrument host records the UI stack sizes before each instrument frame and launch. After a failed call, it unwinds to those sizes with the error recovery of ImGui, pops the style and colormap pushes of the plot libraries, and drops any half-built plot. One stderr line reports the result. This is best effort. A fault inside an ImGui call can leave the state of that call half-written.

The macOS app does not share UI contexts with an instrument. Host exit destroys the faulted contexts with the process.

### Quarantined Library Retention

An in-process host never closes the library of a quarantined instrument with `dlclose` or `FreeLibrary`. Closing an image runs its static destructors, and this can cause a second fault or a hang. At shutdown, the instrument host also leaves every instrument library mapped, because large dependencies such as libtorch are not safe to unload.

On macOS, process exit unmaps the instrument library. Restart maps the current file in a new host.

## Frame Watchdog

The frame watchdog applies to in-process instrument pages. The instrument host times each `frame()` call. When a call exceeds the budget of about 250 ms for three consecutive frames, the instrument bar shows `slow: long work belongs in background jobs`. The flag stays until the instrument relaunches. The instrument continues to run, and the instrument host tears nothing down.

The macOS app cannot time a call inside another process from its own frame loop. A delayed frame instead leaves the app responsive and exposes Stop.

## Guarded Jobs

The worker threads get the same protection as the frame thread. The instrument host runs every job function submitted through `caliper.jobs.v1` inside the crash guard, on its worker thread. A null dereference, a bad tensor operation or an escaping exception inside a job fails that job with the reason of the guard. The jobs tray shows the reason.

A failed job also quarantines the instrument that submitted it, when the loader can identify the submitter. The loader tracks the submitter by thread. Around each call into an instrument, it marks that instrument as the owner of any job submitted during the call. A job passes its owner on to the jobs that it submits. When an owned job faults, the loader quarantines the instrument before it calls the instrument again. A job that a thread of the instrument itself submits has no owner. That job fails, and the instrument keeps running.

On macOS, the instrument host exits after it reports an owned job fault. The app offers Restart for the new process. An in-process host permits restart after a C++ exception, but not after a signal. Activity logs a `job failed` row before the `quarantined` row of the instrument.

The limits of best-effort containment apply with more force on an in-process worker. A lock that a job held when it took a signal stays held. A bad pointer passed to a host service can leave that service locked too. The macOS process boundary prevents such a fault from corrupting the app, and the app owns its store locks.

Follow these rules in every host:

- Keep job code as careful as any code that runs without protection.
- Poll `cancelled()`, thus the instrument host can stop the job within the ≤ 100 ms contract. An in-process host waits at most 5 s on Home or quit, then detaches the worker. On macOS, the instrument host allows 15 s for service and job cleanup. Incomplete cleanup then faults the instrument host and ends its process.
- Make the object that you pass as `user` outlive the job. Cancel it and wait for it, with a bound, in `on_cleanup`.

## Blueprint-Based Instruments

An [instrument written as a blueprint](manifest.md#blueprint-based-instruments) is a folder with a manifest and a blueprint. The blueprint is a text file of sources, panels, controls, state and a layout. The folder has no library. The loader lists the instrument and never maps or executes anything for it. There is no `dlopen`, no descriptor call and no instrument entry point. Thus the crash guard and the frame watchdog have nothing to guard, and Caliper App never quarantines an instrument written as a blueprint. The app draws it as a page with its own code, from the data that the blueprint names.

The loader checks that the data stays in place and stays small. The manifest names the blueprint by a plain file name, so the blueprint is a file in the folder of the instrument. It must be a regular file and not a symbolic link, wherever the link points. It may hold at most 512 KiB. The loader reads only the first lines of the blueprint, for its format version, when it lists the instrument. The blueprint library of the builder parses and validates the whole blueprint, and it bounds its own work on hostile text.

A person may receive a workspace from anyone, so the loader treats the `instruments/` folder of the open workspace as data too. The loader refuses the manifest of a library instrument there and never opens its library. It reads every manifest there with a size bound of 64 KiB and a bound on its dotted keys before it parses the manifest. A library instrument runs only from the folders that a person installs into or names for development.

## Supply Chain and Data

The loader trusts the files in the folders it scans. These points apply:

- **Digests.** The artifact store ([`caliper.artifacts.v1`](services/caliper-artifacts-v1.md)) keys every stored file by its sha256 digest. Identical bytes are stored once, and a file is always found by its content.
- **Signing is undecided.** The loader does not check a signature on an instrument. The signing of third-party instruments is an open question.
- **Data folders are a convention.** Each instrument gets its own data folder, `data/<id>/` under the app-data root, but nothing enforces it. A library instrument has the file permissions of the person who runs Caliper. It can read any file that the person can read. The restriction on the id only keeps the folder name a single, safe path component.
- **No sandbox.** The process boundary contains native faults, not a hostile instrument. Load only instruments that you trust.
