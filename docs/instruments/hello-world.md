# Hello World

An instrument written in C++ is a shared library that Caliper App loads at runtime. This page walks through the **Hello World** instrument (`ai.caliperapp.hello-world`) on Instrument ABI epoch 4. It explains each library source, the Caliper CLI `caliper new` loop, and the landing screen. For the canonical ML instrument with LibTorch, see [MNIST Example](mnist-example.md).

Caliper App owns the window, renderer, ImGui context, frame loop, job system, stores, docked desktop, persistence, and crash containment ([Architecture](../introduction/architecture.md)). An instrument never creates a window, a graphics context, or an ImGui context. Instead, an instrument supplies three items:

- UI calls through ImGui, ImPlot, and ImPlot3D in `on_frame`.
- Background compute submitted through `caliper.jobs.v1`.
- Per-instance state stored between frames.

```mermaid
flowchart LR
    core["Core build"] -->|"installs"| sdk["Caliper SDK"]
    sdk -->|"caliper new"| project["Instrument project"]
    project -->|"cmake build"| lib["Library and manifest"]
    lib -->|"caliper check"| ready["READY"]
    ready -->|"caliper dev"| run["Running instrument"]
```

The complete **Hello World** instrument lives in `examples/hello_world/`, installs under `share/caliper-sdk/examples/hello_world/` in Caliper SDK, and serves as the embedded template for `caliper new`:

```text
examples/hello_world/
├── hello_world.caliper.toml   # manifest: identity and required host services
├── hello_world.cpp            # instrument: one class and one macro
├── CMakeLists.txt             # build: find_package(caliper-sdk) and caliper_add_instrument()
└── tests/
    └── test_hello_world.cpp   # fixture-host unit test
```

## Library Sources

Install platform toolchains and build Caliper App first, as [Installation](../introduction/installation.md) describes. CMake links each C++ instrument dependency from a fixed source:

| Library | Source | Link Target | Notes |
|---|---|---|---|
| Caliper SDK headers | Installed `caliper-sdk` package (`sdk/include/`) | `caliper::sdk` | Header-only INTERFACE target for Instrument ABI, services, sugar, and adapters. |
| ImGui, ImPlot, ImPlot3D, FileDialog | Pinned sources inside `caliper-sdk` | `caliper::ui_stack` | Compiled in the instrument build without a graphics backend. Do not supply another copy because the pin is part of Instrument ABI ([Compatibility and Epochs](../development/compatibility-and-epochs.md)). |
| LibTorch | Prebuilt archive named by Caliper SDK | `caliper_add_instrument(... TORCH)` | Links the LibTorch version of Caliper App and records it in the manifest. `caliper` and `libcaliper` do not link LibTorch ([Architecture](../introduction/architecture.md#design-decisions)). |
| curl, zlib | Platform system libraries | `CURL::libcurl`, `ZLIB::ZLIB` | Optional for instruments that download or decompress data. |
| DuckDB | Host-internal | Not exposed | No DuckDB type crosses Instrument ABI. Use `caliper.metrics.v1`, `caliper.artifacts.v1`, and `caliper.data.v1` instead. |

[Caliper SDK Package](sdk-package.md) describes the installed package layout in full.

## Manifest

Caliper App reads `hello_world.caliper.toml` before it loads any instrument code. The manifest declares the instrument identity, Instrument ABI epoch, minimum host version, and required framework services:

```toml
--8<-- "examples/hello_world/hello_world.caliper.toml"
```

The `required` list acts as a gate. If the app cannot provide `caliper.ui.v1` or `caliper.log.v1`, it refuses to load the instrument. The `id`, `version`, and `services` fields must match the arguments in `CALIPER_INSTRUMENT` byte for byte, or the loader rejects the instrument. [Manifest](manifest.md) gives the full schema.

## Macro

One header and one class form the C++ surface. `#include <caliper/caliper.hpp>` includes the sugar layer (`Instrument`, `Host`, and `Frame`) and the pinned ImGui and ImPlot stack:

```cpp title="examples/hello_world/hello_world.cpp"
--8<-- "examples/hello_world/hello_world.cpp"
```

`CALIPER_INSTRUMENT(HelloWorldInstrument, ...)` generates the Instrument ABI glue for epoch 4 without manual `extern "C"` code. It exports `caliper_instrument_descriptor` and wraps every entry point in an exception wall. It also calls `ui::connect()` to share the UI contexts and allocators of Caliper App. The argument order is fixed: `id`, `version`, `name`, `summary`, `tag`, and `services`.

## Instrument Lifecycle

An instrument class overrides three methods from `caliper::Instrument`:

- **`on_init(Host& host)`:** Runs once when the instrument opens. Keep the `Host*` pointer for the instrument lifetime and probe required and optional services. Log through `host.log_info(...)` instead of `printf` ([Instrument Debugging](instrument-debugging.md)). Return `false` to abort loading.
- **`on_frame(const Frame& f)`:** Runs on the frame thread on each frame. Keep it fast because it shares the frame thread with Caliper App. `f.fb_width` and `f.fb_height` are physical pixels, and `f.dpi_scale` converts them to logical ImGui units. Drive animation from `f.time_sec` and `f.delta_sec`, never from wall-clock sleeps.
- **`on_cleanup()`:** Runs when the instrument closes. Cancel jobs, wait with a bound, release textures, persist state, and return. Do not call host services after `on_cleanup()` returns.

Hello World also checks two test environment variables in `on_init`. `CALIPER_HELLO_WORLD_CRASH` triggers a fault on the first frame for quarantine tests, and `CALIPER_HELLO_WORLD_INIT_FAIL` makes `on_init` return `false` for load-failure tests. Normal instruments do not need those hooks.

## Input Buttons

The button above the plot illustrates three rules of immediate-mode UI in ImGui:

- **Widgets draw and report together:** `ImGui::Button(...)` draws the button and returns `true` on the single click frame with no callback or event queue:
  ```cpp
  if (ImGui::Button(playing_ ? "Pause" : "Play")) playing_ = !playing_;
  ```
- **Labels derive from state each frame:** One button sets its label from `playing_` and updates on the next frame after a click.
- **State lives on the instrument class:** Store `playing_` as a member of `HelloWorldInstrument`, not as a function-local `static`.

Because `f.time_sec` advances continuously, Hello World keeps its own `phase_` member and adds `f.delta_sec` only while `playing_` is true:

```cpp
if (playing_) phase_ += (float)f.delta_sec;
```

## Build

Build C++ instruments against the installed Caliper SDK in a folder outside the Caliper repository. First build Caliper App and install the package from the checkout ([Installation](../introduction/installation.md)):

```bash
cmake --preset release
cmake --build --preset release
cmake --install cmake-build-release --prefix "$HOME/caliper-sdk" --component sdk
CALIPER="$PWD/cmake-build-release/caliper"
```

Next copy `examples/hello_world` to a standalone folder and build it:

```bash
mkdir -p "$HOME/caliper-instruments"
cp -R examples/hello_world "$HOME/caliper-instruments/hello_world"
cd "$HOME/caliper-instruments/hello_world"
cmake -S . -B build -DCMAKE_PREFIX_PATH="$HOME/caliper-sdk" -DCMAKE_BUILD_TYPE=Release
cmake --build build
ls build/instruments/   # libhello_world.dylib + hello_world.caliper.toml
```

The `CMakeLists.txt` file calls `find_package(caliper-sdk)` and `caliper_add_instrument()`:

```cmake title="examples/hello_world/CMakeLists.txt"
--8<-- "examples/hello_world/CMakeLists.txt"
```

For an ML instrument that links LibTorch, see `examples/mnist/CMakeLists.txt` in [MNIST Example](mnist-example.md#manifest-and-build), which passes `TORCH` to `caliper_add_instrument()`. Outside the repository, `find_package(caliper-sdk)` provides `caliper_add_instrument()`, links `caliper::sdk` and `caliper::ui_stack`, and validates the manifest at configure time. It also writes a stamped manifest beside the library with the Caliper SDK version and UI-stack hash ([Caliper SDK Package](sdk-package.md)).

## Development Loop

Use `caliper new` to create a fresh instrument project instead of a copy of `examples/hello_world`:

```bash
# 1. Once, in the Caliper checkout: build Caliper App and install Caliper SDK
cmake --preset release
cmake --build --preset release
cmake --install cmake-build-release --prefix "$HOME/caliper-sdk" --component sdk
CALIPER="$PWD/cmake-build-release/caliper"

# 2. Create a standalone instrument project
"$CALIPER" new my-viewer "$HOME/caliper-instruments/my_viewer"

# 3. Configure, build, and run the fixture-host unit test
cd "$HOME/caliper-instruments/my_viewer"
cmake -S . -B build -DCMAKE_PREFIX_PATH="$HOME/caliper-sdk" -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build

# 4. Check and run in Caliper App
"$CALIPER" check build/instruments
"$CALIPER" dev build/instruments
```

`caliper new my-viewer` creates `dev.example.my-viewer` with stem `my_viewer`, a manifest, `CMakeLists.txt`, a starter window, and a fixture-host test. Pass a full reverse-DNS id such as `com.example.my-viewer` to set a custom id ([Instrument Commands](../reference/instrument-commands.md#caliper-new)).

To skip the landing screen on each restart, set `CALIPER_AUTOLAUNCH`:

```bash
CALIPER_AUTOLAUNCH=dev.example.my-viewer "$CALIPER" dev build/instruments
```

Set `CALIPER_EXIT_AFTER=<sec>` for timed automated exits. In CLion, open the instrument folder as its own project and add `-DCMAKE_PREFIX_PATH=<sdk prefix>` to CMake options. Put downloads, caches, and scratch files inside `host.data_dir()`, which `CALIPER_DATA_DIR` relocates ([Folders and Environment](../reference/folders-and-environment.md)).

Inside the Caliper repository, the core build compiles no instruments unless `CALIPER_BUILD_INSTRUMENTS=ON`, except the `examples/hello_world` and `examples/mnist` test fixtures. `scripts/build_instruments_against_sdk.sh <core build folder> <work folder> [instrument folder...]` installs Caliper SDK and builds repository instruments standalone against it.

## Instrument Loading

Run `caliper check` first to validate the manifest and library without a window:

```bash
"$CALIPER" check build/instruments
```

```text
READY  ai.caliperapp.hello-world  0.1.0  library  <instrument folder>/build/instruments
1 of 1 instruments pass the checks
```

Then start the app with the build folder searched first:

```bash
"$CALIPER" dev build/instruments
```

On Windows the executable is `cmake-build-release\caliper.exe`. `caliper dev` searches the given folder before every other instrument folder, ahead of `--instruments <dir>` and `CALIPER_INSTRUMENT_PATH`. At equal versions, Caliper App loads the first copy and marks duplicates `SHADOWED`. On macOS, return Home and launch again after each rebuild. The new instrument host loads the rebuilt library. On Windows, the app keeps a library mapped until exit, so quit and run `caliper dev` again.

To install the instrument for regular use, run `"$CALIPER" install build/instruments`. That command checks and copies the library and manifest into the user instruments folder ([Caliper CLI](../reference/cli.md)).

## App Visibility

Hello World appears in the **Instruments** section of the landing screen. Select the row and press Enter, or double-click it, to open the instrument. If the row is absent, run `caliper check` on the folder. If the status is `REFUSED`, `FAILED`, or `QUARANTINED`, the **Inspector** beside the list shows the loader reason ([Refusal Messages](../reference/refusal-messages.md)). Press Esc or click **Home** to return to the landing screen.

## Landing Screen

Start `./cmake-build-release/caliper` to open Caliper App. The app opens the last workspace again, a project or a demo, and shows it ([Session Recovery](../builder/workspace.md#session-recovery)). When there is no last workspace, the app shows the landing screen. In a workspace, press Esc or click **Home** to show the landing screen.

The landing screen has a command bar at the top, a rail at the left, one content area, and a status bar. The status bar shows the newest event at its left, and the backend, the GPU, the memory, and the instrument count at its right. The status bar does not show your own actions: opening an instrument, going Home, and the commands that you give in the interface. The Event Log window lists them.

Click the left of the status bar, which shows the newest event or the words Event Log, to open the **Event Log** window. The window shows each event with its time, its name, its object, and its detail, newest first. Click the event again, or press Esc in the window, to close it. The app keeps the newest 500 events in memory and stores none of them.

The rail shows the Caliper icon, the CALIPER wordmark, and the version. Below them are four sections. Click a section, or press `⌘1` to `⌘4`, to show it in the content area.

| Section | Contents |
|---|---|
| **Projects** | The recent projects, with `New Project`, **Open Project**, and **Attach Session**. |
| **Demos** | The built-in demos with their parts and status, and the inspector of the selected demo with its **Launch** button. |
| **Instruments** | Every installed instrument with name, id, version, tag, and status (`READY`, `ACTIVE`, `REFUSED`, `FAILED`, or `QUARANTINED`). Only `READY` rows launch. Click a header to sort. The Inspector shows the selected manifest and **Launch**, or the refusal reason beside a disabled button. The instruments of the open project are in its workspace, not in this list. |
| **Sessions** | The live sessions and streams on this machine ([Training Script Attachment](#training-script-attachment)). |

### Projects

A project is a folder that Caliper App opens as its workspace, and any folder opens. The list shows the recent projects, newest first. Each row shows the folder name, and under it the full path of the folder. **Open** at the right of a row marks the open project, which stays open while the landing screen shows. A row whose folder is missing is muted, shows **Not found**, and does not open.

Double-click a row, or select it and press Enter, to open its project. The project opens in its workspace, on the instrument that was open in it ([Project Tabs](../builder/workspace.md#project-tabs)). The open project shows its workspace again. Right-click a row for **Open**, **Show in Finder**, and **Remove from Recent Projects**. **Show in Finder** shows the folder in a Finder window. Removal takes the project off the list and keeps its files. For a missing folder, **Open** and **Show in Finder** are disabled.

Type in the command bar to search the projects as you type. Every space-separated term must match the folder name or the path, in any case. During a search, the heading gives the number of rows that match, such as "2 of 8 projects". When no row matches, the list says so.

With no recent project, the section shows "No recent projects." and the **New Project** and **Open Project** buttons.

`New Project` asks for a name and a location. **Browse** opens the folder panel of macOS for the location, where you can also make a folder. **Create** makes the folder `<Location>/<Name>`, adds it to the list, and opens it. **Create** refuses a name that is already a folder in the location. Click **Open Project** or press F2 to choose a folder in the macOS folder panel. The app opens the folder that you choose. On Windows and Linux, the app shows its own folder dialog. When the open instrument has unsaved changes, the app asks to save them before it opens another project. For `New Project`, the app asks before it makes the folder, so **Cancel** makes no folder.

The list is the file `recent-projects.json` in the app-data folder, with the path and the last time that the app opened each project. The app adds a project when it opens the project from the landing screen, from `--workspace`, or at start. It also adds the default workspace when it first opens that folder. A demo keeps its own workspace and does not go on the list.

### Command Bar and Keys

The button and section tooltips show their shortcuts. The command bar searches the projects in Projects, and it filters the demos and the instruments in their sections, as you type. Every space-separated term must match the name, id, or tag in any case. If the filter hides the selected row, the selection moves to the top match. Enter opens the selected row of the section that shows.

| Key | Action |
|---|---|
| `⌘K` | Focus the command bar. |
| `⌘1`–`⌘4` | Show Projects, Demos, Instruments, or Sessions. |
| `↑` / `↓` | Move the selection in the list of the section that shows. |
| `Esc` | Clear the filter, or return Home when no popup or text field uses it. |
| `Enter` | Open the selected project or demo, or launch the selected instrument. A double-click does the same. |
| `⌘R` | Unload and relaunch an instrument quarantined by a C++ exception. After a signal, restart the app. |
| `F2` | Open a project folder. |
| `F4` | Show the live sessions and streams. Press Enter to attach. |
| `F5` | Open the live page of the attached session. |

On Windows and Linux, use `Ctrl` in place of `⌘`.

### Training Script Attachment

A script that calls `caliper.show()` in Caliper Py opens a live session on macOS Metal. Press `F4` to list sessions in `~/Library/Application Support/Caliper/live/` and `caliper.serve()` streams, newest first ([Caliper Viewer Attachment](../python/script-attachment.md)).

| Column | Contents |
|---|---|
| **Script** | Script name |
| **Pid** | Process identifier |
| **Started** | Session start time |
| **State** | `running`, `starting`, `closing`, `viewed by <pid>`, `protocol v<N>`, `stream`, or `attached` |
| **Views** | Names of views the script published |

Only `running`, `starting`, and `stream` rows attach. Caliper App removes stale session files from killed scripts on the next listing. Attachment opens the live page while the script runs. Click **Detach** or press ⌘D to detach while training continues. When the script exits, views retain their last frames and the bar shows `SESSION ENDED`. `CALIPER_AUTOATTACH=<pid>` and `CALIPER_HOME_AFTER=<seconds>` automate attachment and Home return for screenshots and headless tests.

### Jobs and Window Layout

The **Jobs** tray sits above the status bar while a job runs or a failure stays visible. It shows progress with a `cancel` button, lists failed jobs with reasons, and stays open until you click `clear finished`.

The app saves window layout in `imgui.ini` inside the app-data folder. Delete `imgui.ini` to restore defaults. The window opens at 95% of the screen work area unless `CALIPER_WINDOW_SIZE=<W>x<H>` (for example `1440x900`) sets a valid size.
