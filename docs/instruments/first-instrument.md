# First Instrument

An instrument written in C++ is a shared library that the Caliper host loads at run time. This page walks through the **Hello World** instrument on ABI epoch 4, explains where each library comes from, and shows the `caliper new` loop and the landing screen. For the canonical LibTorch ML instrument, see `examples/mnist/instrument/`.

The host owns the window, renderer, ImGui context, frame loop, job system, stores, docked desktop, persistence, and crash containment ([Architecture](../introduction/architecture.md)). An instrument never creates a window, a graphics context, or an ImGui context. Instead, an instrument supplies three things: UI calls through ImGui, ImPlot, and ImPlot3D in `on_frame`, compute submitted through `jobs.v1`, and per-instance state kept between frames.

```mermaid
flowchart LR
    core["Core build"] -->|"installs"| sdk["SDK package"]
    sdk -->|"caliper new"| project["Instrument project"]
    project -->|"cmake build"| lib["Library and manifest"]
    lib -->|"caliper check"| ready["READY"]
    ready -->|"caliper dev"| run["Running instrument"]
```

The whole **Hello World** instrument lives in `examples/hello_world/` and builds the same way in a folder outside the repository:

```
examples/hello_world/
├── hello_world.caliper.toml   # the manifest — identity and required host services
├── hello_world.cpp            # the instrument — one class and one macro
└── CMakeLists.txt             # the build — find_package(caliper-sdk) and caliper_add_instrument()
```

## Library Sources

Install platform toolchains first as described in `README.md`. CMake links each C++ instrument dependency from a fixed source:

| Library | Source | Link Target | Notes |
|---|---|---|---|
| SDK headers | Installed `caliper-sdk` package (`sdk/include/`) | `caliper::sdk` | Header-only INTERFACE target for ABI, services, sugar, and adapters. |
| ImGui, ImPlot, ImPlot3D, FileDialog | Pinned sources inside `caliper-sdk` | `caliper::ui_stack` | Compiled in your instrument build without a graphics backend. Never bring your own copy because the pin is part of the ABI ([Compatibility and Epochs](../development/compatibility-and-epochs.md)). |
| LibTorch | Prebuilt archive named by the SDK | `caliper_add_instrument(... TORCH)` | Links the host LibTorch version and records it in the manifest. `caliper` and `libcaliper` do not link LibTorch ([Architecture](../introduction/architecture.md#design-decisions)). |
| curl, zlib | Platform system SDK | `CURL::libcurl`, `ZLIB::ZLIB` | Optional for instruments that download or decompress data. |
| DuckDB | Host-internal | Not exposed | No DuckDB type crosses the ABI. Use `metrics.v1`, `artifacts.v1`, and `data.v1` instead. |

[SDK Package](sdk-package.md) describes the installed package layout.

## Manifest

The host reads `hello_world.caliper.toml` **before it loads any instrument code**. The manifest declares instrument identity, ABI epoch, minimum host version, and required framework services:

```toml
--8<-- "examples/hello_world/hello_world.caliper.toml"
```

The `required` services act as a gate. If the host cannot provide `caliper.ui.v1` or `caliper.log.v1`, it refuses to load the instrument. The `id`, `version`, and `services` fields must match the arguments in `CALIPER_INSTRUMENT` byte for byte, or the loader rejects the instrument. See [Manifest](manifest.md) for the full schema.

## Macro

One header and one class form the C++ surface. `#include <caliper/caliper.hpp>` includes the sugar layer (`Instrument`, `Host`, and `Frame`) and the pinned ImGui and ImPlot stack:

```cpp title="examples/hello_world/hello_world.cpp"
--8<-- "examples/hello_world/hello_world.cpp"
```

`CALIPER_INSTRUMENT(HelloWorldInstrument, ...)` generates the epoch-4 C ABI glue without manual `extern "C"` code. It exports `caliper_instrument_descriptor`, wraps every entry point in an exception wall, and calls `ui::connect()` to share the host ImGui and ImPlot contexts and allocators. The argument order is fixed: `id`, `version`, `name`, `summary`, `tag`, `services`.

## Instrument Lifecycle

Your class overrides three methods from `caliper::Instrument`:

- **`on_init(Host& host)`** runs once at open. Keep the `Host*` pointer for the instrument lifetime, probe required and optional services, and log through `host.log_info(...)` instead of `printf` ([Instrument Debugging](instrument-debugging.md)). Return `false` to abort loading.
- **`on_frame(const Frame& f)`** runs on the frame thread every frame. Keep it fast because it shares the frame thread with the host. `f.fb_width` and `f.fb_height` are physical pixels, and `f.dpi_scale` converts to logical ImGui units. Drive animation from `f.time_sec` and `f.delta_sec`, never from wall-clock sleeps.
- **`on_cleanup()`** runs at close. Cancel jobs, wait with a bound, release textures, persist state, and return. Do not touch host services after `on_cleanup()` returns.

Hello World also reads `CALIPER_HELLO_WORLD_CRASH` in `on_init` to trigger a fault in loader quarantine tests. Your own instruments do not need that hook.

## Input Buttons

The button above the plot illustrates three rules of immediate-mode UI in ImGui:

- **A widget both draws and reports:** `ImGui::Button(...)` draws the button and returns `true` on the single click frame with no callback or event queue:
  ```cpp
  if (ImGui::Button(playing_ ? "Pause" : "Play")) playing_ = !playing_;
  ```
- **The label comes from state every frame:** One button derives its label from `playing_` and updates on the next frame when clicked.
- **State lives on your class, not in ImGui:** Store `playing_` as a member of `HelloWorldInstrument`, not a function-local `static`.

Because `f.time_sec` advances continuously, Hello World keeps its own `phase_` member and adds `f.delta_sec` only while `playing_` is true:

```cpp
if (playing_) phase_ += (float)f.delta_sec;
```

## Build

Instruments written in C++ build against the installed SDK in a folder outside the Caliper repository. First build the host and install the SDK from your checkout:

```bash
cmake --preset release
cmake --build --preset release
cmake --install cmake-build-release --prefix "$HOME/caliper-sdk" --component sdk
CALIPER="$PWD/cmake-build-release/caliper"
```

Next copy `examples/hello_world` to your own folder and build it:

```bash
mkdir -p "$HOME/caliper-instruments"
cp -R examples/hello_world "$HOME/caliper-instruments/hello_world"
cd "$HOME/caliper-instruments/hello_world"
cmake -S . -B build -DCMAKE_PREFIX_PATH="$HOME/caliper-sdk" -DCMAKE_BUILD_TYPE=Release
cmake --build build
ls build/instruments/   # libhello_world.dylib + hello_world.caliper.toml
```

The `CMakeLists.txt` is concise:

```cmake title="examples/hello_world/CMakeLists.txt"
--8<-- "examples/hello_world/CMakeLists.txt"
```

For an ML instrument, copy `examples/mnist/instrument/CMakeLists.txt` instead, which adds `TORCH` to `caliper_add_instrument()`. When you build outside the repository, `find_package(caliper-sdk)` provides `caliper_add_instrument()`, links `caliper::sdk` and `caliper::ui_stack`, validates the manifest at configure time, and writes a stamped manifest beside the library with the SDK version and UI-stack hash ([SDK Package](sdk-package.md)).

## Development Loop

To create a new instrument project instead of a copy of `examples/hello_world`, use `caliper new`:

```bash
# 1. Once, in the Caliper checkout: build the host and install the SDK
cmake --preset release
cmake --build --preset release
cmake --install cmake-build-release --prefix "$HOME/caliper-sdk" --component sdk
CALIPER="$PWD/cmake-build-release/caliper"

# 2. Create a standalone instrument project
"$CALIPER" new my-viewer "$HOME/caliper-instruments/my-viewer"

# 3. Configure, build, and run the fixture-host unit test
cd "$HOME/caliper-instruments/my-viewer"
cmake -S . -B build -DCMAKE_PREFIX_PATH="$HOME/caliper-sdk" -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build

# 4. Check and run in the host
"$CALIPER" check build/instruments
"$CALIPER" dev build/instruments
```

`caliper new my-viewer` creates `dev.example.my-viewer` with stem `my_viewer`, a manifest, `CMakeLists.txt`, a starter window, and a fixture-host test. Pass a full reverse-DNS id such as `com.example.my-viewer` to set a custom id ([Instrument Commands](../reference/instrument-commands.md#caliper-new)).

To skip the landing screen on each restart, set `CALIPER_AUTOLAUNCH`:

```bash
CALIPER_AUTOLAUNCH=dev.example.my-viewer "$CALIPER" dev build/instruments
```

Set `CALIPER_EXIT_AFTER=<sec>` for timed automated exits. In CLion, open the instrument folder as its own project and add `-DCMAKE_PREFIX_PATH=<sdk prefix>` to CMake options. Put downloads, caches, and scratch files only inside `host.data_dir()`, which `CALIPER_DATA_DIR` relocates ([Folders and Environment](../reference/folders-and-environment.md)).

Inside the Caliper repository, the core build compiles no instruments unless `CALIPER_BUILD_INSTRUMENTS=ON`, except `examples/hello_world` and `examples/mnist/instrument` test fixtures. `scripts/build_instruments_against_sdk.sh <core build folder> <work folder> [instrument folder...]` installs the SDK and builds repository instruments standalone against it.

## Instrument Loading

First run `caliper check` to verify the manifest and library without a window:

```bash
"$CALIPER" check build/instruments
```

```text
READY  ai.caliperapp.hello-world  0.1.0  library  <your folder>/build/instruments
1 of 1 instruments pass the checks
```

Then start Caliper with your build folder searched first:

```bash
"$CALIPER" dev build/instruments
```

On Windows the executable is `cmake-build-release\caliper.exe`. `caliper dev` searches your folder before every other instrument folder, ahead of `--instruments <dir>` and `CALIPER_INSTRUMENT_PATH`. At equal versions, the host loads the first copy and marks duplicates `SHADOWED`. The host keeps a library mapped until exit, so quit Caliper and run `caliper dev` again after each rebuild.

To keep the instrument installed, run `"$CALIPER" install build/instruments`, which checks and copies the library and manifest into the user instruments folder ([CLI](../reference/cli.md)).

## App Visibility

Hello World appears in the **Instruments** pane of the landing screen. Select the row and press Enter, or double-click it, to open the instrument. If the row is absent, run `caliper check` on the folder. If the status is `REFUSED`, `FAILED`, or `QUARANTINED`, the **Inspector** pane shows the loader reason ([Refusal Messages](../reference/refusal-messages.md)). Press Esc or click `esc Home` to return to the landing screen.

## Landing Screen

Running `./cmake-build-release/caliper` opens the landing screen. It holds a command bar, four docked panes, and a status bar that displays backend, GPU, memory, and instrument counts.

| Pane | Contents |
|---|---|
| **Projects** | Workspace instruments written as specs, one per row, plus `F2 Open folder` (disabled), `F3 New dashboard` ([Builder Pane](../builder/builder-pane.md)), and `F4 Attach to process` ([Training Script Attachment](#training-script-attachment)). |
| **Instruments** | Every installed instrument with name, id, version, tag, and status (`READY`, `ACTIVE`, `REFUSED`, `FAILED`, or `QUARANTINED`). Only `READY` rows launch. Click a header to sort. |
| **Inspector** | Selected instrument manifest and `⏎ Launch` button, or the refusal reason beside a disabled button. |
| **Activity** | Active jobs followed by the host log, newest first. |

The command bar filters Projects and Instruments as you type. Every space-separated term must match name, id, or tag in any case. If the filter hides the selected row, selection moves to the top match so Enter launches the highlighted row.

| Key | Action |
|---|---|
| `⌘K` | Focus the command bar. |
| `↑` / `↓` | Move selection across Projects and Instruments as one list. |
| `Esc` | Clear the filter and focus Instruments, or return Home when no popup or text field uses it. |
| `Enter` | Launch the selected instrument. A double-click does the same. |
| `⌘1`–`⌘4` | Focus Projects, Instruments, Inspector, or Activity. |
| `⌘R` | Unload and relaunch an instrument quarantined by a C++ exception. After a signal, restart Caliper. |
| `F4` | List live sessions and streams. Press Enter to attach or Esc to return. |
| `F5` | Open the live page of the attached session. |
| `F6` | Open the spec page of the instrument open in the builder. |

On Windows and Linux, use `Ctrl` in place of `⌘`.

### Training Script Attachment

A Python script that calls `caliper.show()` opens a live session on macOS Metal. Press `F4` to list sessions in `~/Library/Application Support/Caliper/live/` and `caliper.serve()` streams, newest first ([Script Attachment](../python/script-attachment.md)).

| Column | Contents |
|---|---|
| **Script** | Script name |
| **Pid** | Process identifier |
| **Started** | Session start time |
| **State** | `running`, `starting`, `closing`, `viewed by <pid>`, `protocol v<N>`, `stream`, or `attached` |
| **Views** | Names of views the script published |

Only `running`, `starting`, and `stream` rows attach. Stale session files from killed scripts are removed on the next listing. Attaching opens a live page without stalling the script, and `⌘D Detach` detaches while training continues. When the script exits, views retain their last frames and the bar shows `SESSION ENDED`. `CALIPER_AUTOATTACH=<pid>` and `CALIPER_HOME_AFTER=<seconds>` automate attachment and Home return for screenshots and headless tests.

### Jobs and Window Layout

The **Jobs** tray sits above the status bar while a job runs or a failure stays visible. It shows progress with a `cancel` button, lists failed jobs with reasons, and stays open until you click `clear finished`.

Caliper saves window layout in `imgui.ini` inside the app-data folder. Landing panes stay docked and only dividers move. Delete `imgui.ini` to restore defaults. The window opens at 95% of the screen work area unless `CALIPER_WINDOW_SIZE=<W>x<H>` (for example `1440x900`) sets a valid size.
