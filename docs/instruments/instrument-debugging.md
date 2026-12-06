# Instrument Debugging

Caliper App on macOS loads each instrument library into a separate `caliper-instrument-host` process. To debug initialization, start LLDB in wait mode before you open the instrument. A `Debug` build of the dylib carries your symbols. As a result, the debugger steps through source lines and hits breakpoints inside `on_init`, `on_frame`, and `on_cleanup`.

```mermaid
flowchart LR
    build["Debug build"] -->|"caliper dev"| app["Caliper App"]
    app --> host["Instrument host process"]
    host -->|"attach"| dbg["Debugger"]
    dbg --> bp["Breakpoints bind"]
```

Breakpoints in the instrument bind after the instrument host loads the library. `caliper shot`, Windows, and embed hosts load the library into their own process.

## Instrument Host Process

On macOS, Caliper App always starts `caliper-instrument-host` for a library instrument. This rule also applies to `caliper dev`. Each child loads one library and owns its UI contexts, jobs, and Metal device. The child sends complete frames to the page. No environment switch selects the old in-process path.

The child serves all IDs in the [service catalog](services/service-catalog.md). If the manifest or library descriptor requires an unknown service, the app refuses the launch with `app.instrument_process_service`. Blueprint instruments, Windows, and embed hosts use their usual execution paths.

If the child crashes, select **Restart** on the fault card in the Inspector. The new process loads the library from disk. You can replace the library with a new build before you select **Restart**. If the child sends no frames, the app shows **Stop** and continues to accept commands. You can wait or stop the process. The app has no automatic timeout for a stalled frame.

During a resize, the app shows the loading bar until it has a complete frame at the new size. It then sends clicks for that size. The app combines consecutive pointer moves. If input exceeds the queue limit, the app discards that batch and releases held keys and buttons.

When you return Home, the Inspector shows `CLOSING` until the child finishes cleanup. The app also waits for cleanup when you quit. If you switch workspaces during cleanup, the Inspector still lists the closing process. Select **Stop** there if cleanup stalls.

The `app.stop_instrument` command stops the process for the specified manifest ID. If its page is open, the app shows the fault card. If you view another page, that page stays open. The command uses the run permission and has no undo step. The `app.launch` command can restart the instrument after a process fault. It reports `PENDING` until the first complete frame arrives.

## Debugger Attachment

Build both Caliper App and your instrument with debug info. The app builds with the `debug` preset in your Caliper checkout. The instrument builds in its own folder against the installed Caliper SDK with `-DCMAKE_BUILD_TYPE=Debug`, as in [Hello World](hello-world.md#build). Start Caliper App with Caliper CLI (`caliper dev`) and the instrument build folder to load your debug build first.

On macOS, start LLDB in wait mode before you open the instrument. The `-w` option waits for a future process, and `-n` gives its exact executable name. Do not launch Caliper App under the debugger. Then you skip the startup of the app.

**LLDB (command line)**

```bash
cmake --preset debug && cmake --build --preset debug      # in the Caliper checkout
./cmake-build-debug/caliper dev <instrument folder>/build/instruments &
lldb -w -n caliper-instrument-host
```

At the `(lldb)` prompt, set a breakpoint by symbol or by file and line, then continue. Open the instrument after LLDB starts waiting. This order catches `on_init`.

```
(lldb) breakpoint set --name HelloWorldInstrument::on_frame
(lldb) breakpoint set --file hello_world.cpp --line 39
(lldb) continue
```

**CLion**

On macOS, use **Run ▸ Attach to Process…**, filter for `caliper-instrument-host`, and pick the process for the open instrument. On Windows, attach to `caliper` instead. Set breakpoints in your instrument source as usual. CLion resolves them when the dylib is mapped in.

## Host Logging

Do **not** use `printf` or `std::cout` for diagnostics. Log through the `caliper.log.v1` service, which the sugar layer exposes on your `Host`:

```cpp
bool on_init(caliper::Host& host) override {
    host.log_info("hello_world.on_init");           // caliper.log.v1
    // host.log_error("...") for failures
    ...
}
```

Host logging goes to the same sink as the diagnostics of Caliper App, which are the launch console and the dev-mode tail. On macOS, the log proxy sends each line from the instrument host to the app. Each message carries the instrument's identity. Logging keeps working when the dylib's stdio has no terminal, as in a bundled app. Declare `caliper.log.v1` in the `required` list of your manifest, as the Hello World instrument does.

When the loader turns an instrument away, the diagnostic is on the **landing screen** and not in the console. The instrument's row in the Instruments section shows its status: `REFUSED`, `FAILED` or `QUARANTINED`. When you select the row, the Inspector shows the reason under Status and beside the disabled `⏎ Launch` button (see [Refusal Messages](../reference/refusal-messages.md)). The reason is one of these:

- A missing or malformed manifest
- An `id` or `version` that disagrees with the descriptor
- An unmet required service
- An Instrument ABI epoch mismatch

The same rows name the fault for instruments that crashed and were quarantined. The Activity pane logs each `launch failed` and `quarantined` event with the instrument's name. If an instrument does not appear at all, run `caliper check` on its folder. It lists every manifest there, with the status and reason that Caliper App gives, and opens no window ([Instrument Commands](../reference/instrument-commands.md#caliper-check)).

A background job that faults or throws prints one line on the stderr of its host, for example `[jobs] job #3 "train" failed: SIGSEGV (invalid memory access)`. The instrument host inherits the app's stderr on macOS. The jobs tray marks the job `FAILED` with the reason until you press `clear finished`. Activity logs a `job failed` row. If an entry point of the instrument submitted the job, the loader also quarantines the instrument. The status then reads `crashed in background job "train": <reason>` (see [`caliper.jobs.v1`](services/caliper-jobs-v1.md)).

When a fault interrupts UI code in an in-process host, the instrument host unwinds what the instrument left open and prints what it closed. An example is `[ui] unwound after an instrument fault: Missing End() x2, ImPlot: missing EndPlot()`. On macOS, host exit instead destroys the instrument UI contexts.

**In-process restart.** On Windows, a C++ exception permits an in-process restart. Select the instrument and press `Ctrl R Restart` in the Inspector. The app releases the old instance and launches a fresh one. Restart reuses the loaded library, so it runs the same code. To run a rebuilt library, quit and start the app again. Do the same after any signal, when the Inspector says `restart Caliper to reload`. On macOS, Restart always starts a new process and loads the current library from disk.

## Data Location

Caliper App gives you a writable directory through `host.data_dir()`. It is the **only** place an instrument reads or writes files. Never build your own paths or put dotfiles in `$HOME`. The directory is `data/<id>/` under the app-data root, named by the manifest id, so two instruments never collide. The app-data root is:

- **macOS:** `~/Library/Application Support/Caliper/`
- **Linux:** `$XDG_DATA_HOME/caliper/`, or `~/.local/share/caliper/` (the folder name is lowercase)
- **Windows:** `%APPDATA%/Caliper/`

`CALIPER_DATA_DIR` moves the whole root. With `CALIPER_DATA_DIR=/path/to/caliper-try`, an instrument with the id `com.example.viewer` gets `/path/to/caliper-try/data/com.example.viewer/`. Use this to run an instrument against an empty data folder. `caliper shot` uses a temporary root of its own unless `CALIPER_DATA_DIR` is set (see [Shot and Serve Commands](../reference/shot-and-serve-commands.md#caliper-shot)).

An instrument can build `data_dir() + "/settings.txt"` and keep a value across relaunches. The app also keeps `.caliper-data.toml` there for an instrument that declares a data schema. Leave that file alone.

The stored files are plain files and not a database. When one looks wrong, inspect it on disk. To reset to defaults, delete it and relaunch.

## Frame Stall Diagnosis

A window that runs at 2 fps while the instrument does nothing has a frame-thread stall. Start with what Caliper App tells you. Then narrow the cause with timers, from the outside in.

**The frame watchdog.** An in-process host times the `on_frame` call of the instrument. When it exceeds about 250 ms for three consecutive frames, the menu bar shows `slow: long work belongs in background jobs`. The flag stays until you relaunch the instrument (see [Trust Model](trust-model.md#frame-watchdog)). The watchdog times only `on_frame`. A stall in rendering, in presenting, or in contention with another thread does not raise it. On macOS, use the instrument host debugger and the app's Stop control instead.

**The probe ladder.** Add temporary timers and log the result through `caliper.log.v1`. Go down one rung at a time, because a timer on a lower rung cannot see time spent on a higher one:

1. **The frame gap around rendering.** Compare the time between two consecutive frames with the time inside your `on_frame`. If the gap is long and `on_frame` is short, the time goes to the render or present step of the app. It can also go to a lock wait shared with a worker thread.
2. **The loop phases.** Time each frame-loop phase of Caliper App: event polling, instrument frame, UI draw, render, and present. This names the phase that owns the gap.
3. **The instrument's draw phases.** If the instrument frame owns the time, time each window's drawing block, each texture update and each service call inside `on_frame`.

Timers inside the instrument alone mislead. They hide a cost in the app and do not name the call that blocked.

**The usual cause is I/O on the frame thread.** The frame thread does no I/O: no file access, no network call, no SQL query and no store call ([Frame Loop](../introduction/architecture.md#frame-loop)). The cost of that work differs by platform and by session age, so it can freeze the window on one machine only. These fixes apply to any instrument:

- Run the work on a thread the instrument owns, or in a job for work the user cares about. Publish the result to the frame thread under a lock with a generation counter.
- Build tables for live visualization as `TEMP` tables. They live in memory and do not write to the store's log (see [`caliper.data.v1`](services/caliper-data-v1.md#persistence-and-rebuilds)).
- Create a texture once and call `update_texture` afterward. On Vulkan with CUDA, a create costs more than an update, so a release and re-create at every refresh is a frame-thread cost.
- Run expensive probes only while the window that shows them is open.

## Headless Testing

Use the fixture host (`caliper::sdk_testing`, `<caliper/fixture_host.h>`) to unit-test instrument logic without a window. The fixture fakes `get_service` with service tables that your test injects through `provide`. `tests/test_sugar_services.cpp` shows the full pattern, and `caliper new` generates a fixture-host test in every new instrument project.

## Instrument Rules

Follow five core rules in every external C++ instrument:

- **No raw graphics calls:** Never call OpenGL, Metal, or Vulkan directly from an instrument ([Architecture](../introduction/architecture.md#design-decisions)). Draw through ImGui, ImPlot, and ImPlot3D, and upload tensors through `tensor_bridge.v1` so the instrument runs identically on every backend.
- **Frame thread vs worker thread:** Call `tensor_bridge.v1` only on the frame thread. Run LibTorch operations and `data.v1` queries only on worker threads ([MNIST Example](mnist-example.md#background-training)).
- **Cancel within 100 ms:** Honor cancellation within 100 ms in every job loop by checking cancel status once per batch and once per download chunk.
- **Exception boundary:** Do not catch exceptions across the Instrument ABI boundary. The exception walls in C++ sugar already stop throws before they reach the instrument host. Handle errors normally inside your instrument code.
- **Visible optional service degradation:** Degrade visibly when an optional service is absent. Show a disabled panel such as `metrics: absent (ok)` instead of silent failure.
