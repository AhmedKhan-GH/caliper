# Folders and Environment

Caliper keeps its files in one app-data folder. It reads the environment variables below, and it writes startup log lines that name the renderer and device path.

## App-Data Folder

Caliper App stores all files that it writes under one folder.

| OS | Folder |
|---|---|
| macOS | `~/Library/Application Support/Caliper/` |
| Windows | `%APPDATA%\Caliper\` (the Roaming AppData known folder). If Windows cannot resolve it, `caliper-data/` under the current directory. |
| Linux | `$XDG_DATA_HOME/caliper/` when `XDG_DATA_HOME` is set and not empty, otherwise `~/.local/share/caliper/`. The folder name is lowercase. |

`CALIPER_DATA_DIR` moves the whole folder when it is set and not empty. Caliper App, Caliper CLI subcommands, Caliper C++, Caliper Viewer, and Caliper Py all read it once at the first lookup. An embedding host moves the folder for one core with `CaliperCoreDesc.data_dir`. That setting wins over `CALIPER_DATA_DIR`, except for files under `live/`. See [Caliper C++ View Part Reference](../cpp/embedding-api.md#per-core-settings-and-limits).

A test or hidden run never uses the folder of the OS. These runs are the app with `--hidden` or `CALIPER_HIDDEN=1`, every process with a `CALIPER_TEST_*` variable that is set and not empty, and the test binaries. If such a run would use the folder of the OS, it prints `caliper: <the run> has no data folder of its own and would use your app-data folder <folder>; set CALIPER_DATA_DIR to a folder of its own` on standard error. It then exits with code 1 before it creates anything. Caliper Py raises `caliper._net.AppDataRefused` with the same text from `caliper.serve()` and `caliper.connect()`. Thus a test never drives the app you are running. A folder given explicitly is used as given, even the folder of the OS.

A visible app, the core of an embedding host and `caliper shot` are not test runs by themselves. Without `CALIPER_DATA_DIR`, `shot` keeps its stores and `api.json` in a temporary folder. It only reads the user instruments folder, so you can take a shot of your own instruments.

Caliper App creates the folder on first use. The read-only subcommands `list`, `check`, `info`, `new` and `--help` create nothing in it. `caliper install` writes only the user instruments folder. See [Caliper CLI](cli.md).

The folder holds these items:

| Path | What it holds |
|---|---|
| `instruments/` | The user instruments folder: library instruments and their `.caliper.toml` manifests, plus installed blueprint instruments in `<stem>/` subfolders, unless `CALIPER_USER_INSTRUMENTS_DIR` names another folder. Caliper App searches this folder after development folders and before the `instruments/` folder next to the executable. The `caliper install` subcommand copies instruments into it. See [Caliper CLI](cli.md#search-order). |
| `data/<id>/` | One folder per library instrument, named by the manifest `id`. Caliper App passes it to the instrument as `host.data_dir()`. For an instrument that declares `[data].schema`, `.caliper-data.toml` records the highest schema that has opened the folder. |
| `hub.json` | The hub file, while `caliper serve` runs: the hub's port and session token, for producers on this machine (mode 0600). See [Shot and Serve Commands](shot-and-serve-commands.md#caliper-serve). |
| `api.json` | The Caliper API file while the app or `caliper shot` serves [Caliper API](../agents/http-api.md) (mode 0600). It holds the address, an outside-agent token for reviewed commands, and the blueprint page link. The process removes it on exit, and it never holds your session token. Without `CALIPER_DATA_DIR`, `shot` writes it in its temporary folder. |
| `api-agent-<pid>-<n>.json` | The Caliper API file for an external ACP chat agent or Caliper AI sidecar while that session lasts. It has the same keys as `api.json`, with a dedicated token for reviewed commands (mode 0600). See [Caliper API](../agents/http-api.md#app-startup). |
| `agent-permissions.json` | The modes and the saved rules for agent commands (mode 0600), with the lock file `agent-permissions.json.lock` beside it. You can write it by hand or from a script, and the app reloads it when it changes. See [Permissions File](../agents/side-chat.md#permissions-file). |
| `live/` | The viewer lists the live session records in this folder. On Linux, producers and viewers use `.lock` to coordinate record updates and cleanup. See [Caliper Viewer Attachment](../python/script-attachment.md). |
| `streams/` | Each server writes a private JSON file (mode `0600`) with its stream link and token. The server removes the file on close. The app lists these streams in **Attach Session**. See [Stream Links](../python/stream-links.md). |
| `imgui.ini` | The saved window layout. Delete it to return to the default layouts. |
| `settings.json` | Caliper App preferences. Edit `interface_size` to change the desktop interface size. See [Settings Access](../agents/widget-agent-setup.md#settings-access). |
| `recent-projects.json` | The recent projects of the landing screen: the path and the last-opened time of each project folder. Removal from the list leaves the folders. See [Landing Screen](../instruments/hello-world.md#projects). |
| `metrics.duckdb`, `data.duckdb`, `artifacts.duckdb` | The stores behind [`metrics.v1`](../instruments/services/caliper-metrics-v1.md), [`data.v1`](../instruments/services/caliper-data-v1.md) and [`artifacts.v1`](../instruments/services/caliper-artifacts-v1.md). |
| `artifacts/` | The content-addressed files of `artifacts.v1`. |
| `workspace/` | The builder's default workspace: its loaders, blueprints, saved blueprint-based instruments, the command journal `journal/commands.jsonl` and `workspace.duckdb`. The app creates it when the builder first needs it. `--workspace` or `CALIPER_WORKSPACE` names another folder in its place. See [Workspace](cli.md#workspace). |
| `bin/`, `python/`, `venv/`, `wheels/` | The private Python 3.12 runtime of a packaged macOS install (`uv`, the managed interpreter, the virtual environment, and the bundled `caliper` wheel). `install.sh --uninstall` removes these four folders and keeps the user items above, while `install.sh --uninstall --purge` removes the whole app-data folder ([Uninstall](../introduction/installation.md#uninstall)). |

## Workspace Staging Folder

Caliper uses `instruments/.staging/` inside the workspace for temporary instrument folders. A copy enters the catalog after Caliper publishes both files with one rename. When Caliper renames an instrument, it publishes the new folder before it moves the old folder into staging. An interruption between those moves leaves both instruments readable. To remove an instrument, Caliper moves its folder into staging and deletes it there.

Caliper writes an ownership marker in each staging folder it creates. Before the first catalog scan, Caliper deletes only folders with its generated name and marker.

## Workspace Session Folder

The builder writes the open document, undo and redo stacks, and stacked previews to `session/state.json` under the workspace. The document includes its ID, path, saved text, and working text. The files in `session/blobs/` hold large texts. Each filename is the SHA-256 digest of its contents. Steps that use the same text share one file.

One session owns the workspace checkpoint. A second session receives `session.state_owned`. Commands return as soon as their edits apply. One background writer saves the blobs, then replaces the manifest with an atomic rename. If more edits arrive during a write, the next checkpoint includes them all. The writer removes unused blobs after it commits the manifest.

A normal quit, workspace close, or `SIGTERM` drains pending changes before exit. A workspace switch finishes the old checkpoint on the worker before it opens the next workspace. If `SIGKILL` or a power loss interrupts a write, recovery uses the last complete checkpoint. Edits after that checkpoint can be lost, even if their commands returned success.

If a write fails, the Event Log reports `session.state_write` and the history stays in memory. The next change, an identical edit, or a close retries the write.

A loader file can reach disk before its checkpoint. The loader checks for `history.conflict` before undo changes the file. If the file differs, the command returns `history.undo_failed` and keeps the file.

If the state is corrupt, uses an unsupported version, or refers to a missing blob, the builder moves it to `session/state.json.bad`. It adds a numeric suffix if that name exists. The workspace opens with empty history, and Activity reports the cause. If one undo record is invalid, the builder keeps the steps above it and drops dependent steps in that stack.

## Instrument Host Location

The macOS bundle contains `Contents/MacOS/caliper-instrument-host` beside `caliper`. In a build folder, the two programs also share a folder. Caliper App starts one separate host for each library instrument. The child uses the same instrument data folder as the app. For service requirements, debugger attachment, and restart instructions, see [Instrument Host Process](../instruments/instrument-debugging.md#instrument-host-process).

## Host Variables

The `caliper` executable reads these. The first six are development hooks.

<!-- BEGIN generated env host -->
<!-- Generated by scripts/registry.py from registry/env.toml; do not edit by hand. -->
| Variable | Type | Default | Summary |
|---|---|---|---|
| `CALIPER_AUTOLAUNCH` | `string` | Unset | Launches the instrument with the given manifest id at startup and skips the landing screen. |
| `CALIPER_AUTOATTACH` | `int` | Unset | Attaches once to the live session or `caliper.serve()` stream of the given process id when the landing screen lists it. |
| `CALIPER_EXIT_AFTER` | `float` | Unset | Closes the Caliper App window normally after the given number of seconds and runs full teardown. |
| `CALIPER_HOME_AFTER` | `float` | Unset | Returns to the landing screen once for each page kind after the given number of seconds. |
| `CALIPER_WINDOW_SIZE` | `string` | Unset | Sets window size in screen coordinates such as `1440x900` instead of 95 percent of the work area. |
| `CALIPER_VIEWS_DEBUG` | `bool` | `0` | Set to `1` to show size, data type, device path, latency, and drop data under each view header. |
| `CALIPER_DATA_DIR` | `path` | Unset | Moves the entire [App-Data Folder](#app-data-folder) for Caliper App, Caliper CLI, Caliper C++, Caliper Viewer, and Caliper Py. Settings file: `widget-agent.json, hub.json, api.json`. |
| `CALIPER_WORKSPACE` | `path` | Unset | Sets the [Workspace](cli.md#workspace) folder in place of `workspace/` when `--workspace` is absent. |
| `CALIPER_USER_INSTRUMENTS_DIR` | `path` | Unset | Sets the user instruments folder in place of `instruments/` under the app-data folder. |
| `CALIPER_INSTRUMENT_PATH` | `path_list` | Unset | Lists extra instrument folders with `:` delimiters, or `;` on Windows, before user and shipped folders. See [Build Folders](cli.md#build-folders). |
| `CALIPER_CHROMELESS` | `bool` | `0` | Set to `1` to hide the page bar, status bar, and jobs tray on the instrument page and in [`caliper shot`](shot-and-serve-commands.md#caliper-shot). In the app, press Esc to return to Home from this mode. |
| `CALIPER_FONTS_DIR` | `path` | Unset | Sets the folder that Caliper App searches first for Sternbild UI fonts. |
| `CALIPER_DISPLAY_FONT` | `path` | Unset | Sets the path of the display font file in place of `CaliperDisplay-Regular.otf`. |
| `CALIPER_HUB_FILE` | `path` | Unset | Sets the path of the hub file that `caliper serve` writes and `caliper.connect()` reads. Settings file: `hub.json`. |
| `CALIPER_API` | `bool` | `0` | Set to `1` to serve [Caliper API](../agents/http-api.md) as `--api` does. Caliper App ignores it on Windows ([Windows Limits](cli.md#windows-limits)). Settings file: `api.json`. |
| `CALIPER_AUDIO` | `bool` | `0` | Set to `1` to enable audio publication, wire `audio` negotiation, HTTP `/v0/audio`, playback engines, and the Luau `audio` API. |
| `CALIPER_AUDIO_BACKEND` | `string` | Unset | Selects the desktop audio backend: empty or `auto` for native OS audio, or `null` for headless `ma_backend_null`. |
| `CALIPER_SDK_DIR` | `path` | Unset | Sets the installed Caliper SDK prefix that [`caliper build`](instrument-commands.md#caliper-build) uses. |
| `CALIPER_CMAKE` | `path` | Unset | Sets the CMake executable path that `caliper build` runs in place of `cmake` on `PATH`. |
| `CALIPER_TORCH_DIR` | `path` | Unset | Sets a local LibTorch root or CMake prefix for CMake and Caliper SDK and skips the shared-cache download. |
| `CALIPER_LIBTORCH_CACHE_DIR` | `path` | `~/.cache/caliper/libtorch` | Sets the shared LibTorch cache folder that CMake populates across checkouts and worktrees when `CALIPER_TORCH_DIR` is unset. |
| `CALIPER_SOURCE_CACHE_DIR` | `path` | Unset | Sets one folder where CMake keeps the downloaded dependency archives, so that every build folder unpacks the same copy and a second configure downloads nothing. Unset, each build folder downloads its own. |
| `CALIPER_AGENT_PYTHON` | `path` | Unset | Sets the Python interpreter for Caliper AI to run the inline prompt sidecar on blueprint pages. Settings file: `widget-agent.json`. |
| `CALIPER_AGENT_SOURCE` | `path` | Unset | Sets the source folder that holds `python/caliper/agent` and `src/builder/commands/command_table.json` for Caliper AI. |
| `CALIPER_MODEL_API_KEY` | `string` | Unset | Carries the API key from the system key store to Caliper AI for OpenAI-compatible servers. Settings file: `widget-agent.json: providers.<preset>.base_url`. |
| `CALIPER_RUN_PYTHON` | `path` | Unset | Sets the Python interpreter that the model runner in Caliper App uses for managed runs. |
| `CALIPER_RUN_ID` | `string` | Unset | Carries the unique workspace run id from the model runner in Caliper App to a managed run. |
| `CALIPER_RUN_DIR` | `path` | Unset | Carries the folder path of a managed run from Caliper App to Caliper Py and Caliper C++. |
| `CALIPER_RUN_LINK_FILE` | `path` | Unset | Sets the file path where a managed run writes the stream link of `caliper.serve()` or `Session::serve()`. |
| `CALIPER_RUN_APP_PID` | `int` | Unset | Carries the process id of Caliper App. The managed run exits if Caliper App stops. |
| `CALIPER_RUN_PROMPT` | `string` | Unset | Carries the initial prompt text from the model runner in Caliper App to a managed inference run. |
| `CALIPER_RUN_PARAMS` | `string` | Unset | Carries a JSON object of parameter overrides from Caliper App to a managed run. |
| `CALIPER_RUN_INTERVENTIONS` | `string` | Unset | Carries a JSON array of interventions that a forked run applies before step one. |
| `CALIPER_RUN_RESUME` | `path` | Unset | Carries the path of the checkpoint file that a forked run loads before step one. |
| `CALIPER_RUN_PARENT` | `string` | Unset | Carries the parent run id from the model runner in Caliper App to a forked run. |
| `CALIPER_LOAD_LOG` | `path` | Unset | Appends load stage times from the viewer and the local run to the specified file. |
| `CALIPER_FRAME_LOG` | `path` | Unset | Writes one frame-time and input diagnostic line per frame to the given log file. |
| `CALIPER_MOUSE_LOG` | `path` | Unset | Appends macOS mouse, scroll, and pressure latency samples to the given tab-separated file. |
| `CALIPER_DUCKDB_THREADS` | `int` | Unset | Sets the DuckDB thread count from `1` to `1024` for all three stores instead of the machine-scaled default. |
| `CALIPER_DUCKDB_MEMORY_LIMIT` | `string` | Unset | Sets the DuckDB memory limit such as `4GB` for all three stores instead of the machine-scaled default. |
| `CALIPER_DUCKDB_METRICS_THREADS` | `int` | Unset | Sets the DuckDB thread count from `1` to `1024` for `metrics.duckdb` and overrides `CALIPER_DUCKDB_THREADS`. |
| `CALIPER_DUCKDB_METRICS_MEMORY_LIMIT` | `string` | Unset | Sets the DuckDB memory limit for `metrics.duckdb` and overrides `CALIPER_DUCKDB_MEMORY_LIMIT`. |
| `CALIPER_DUCKDB_DATA_THREADS` | `int` | Unset | Sets the DuckDB thread count from `1` to `1024` for `data.duckdb` and overrides `CALIPER_DUCKDB_THREADS`. |
| `CALIPER_DUCKDB_DATA_MEMORY_LIMIT` | `string` | Unset | Sets the DuckDB memory limit for `data.duckdb` and overrides `CALIPER_DUCKDB_MEMORY_LIMIT`. |
| `CALIPER_DUCKDB_ARTIFACTS_THREADS` | `int` | Unset | Sets the DuckDB thread count from `1` to `1024` for `artifacts.duckdb` and overrides `CALIPER_DUCKDB_THREADS`. |
| `CALIPER_DUCKDB_ARTIFACTS_MEMORY_LIMIT` | `string` | Unset | Sets the DuckDB memory limit for `artifacts.duckdb` and overrides `CALIPER_DUCKDB_MEMORY_LIMIT`. |
| `CALIPER_LOGIN_SHELL` | `string` | `auto` | Controls startup login-shell environment loading on macOS (`auto` when `SHLVL` and `TERM` are unset, `1` to force, `0` to skip). |
| `CALIPER_DEMO_CATALOG` | `path` | Unset | Sets the path of a JSON file that overrides the bundled demo catalog. |
| `CALIPER_NODE_EDITOR` | `bool` | `1` | Set to `0` before you start Caliper App to hide the Graph view in Build mode. |
| `CALIPER_WATCHDOG_SILENCE_MS` | `string` | `30000` | Sets the default silence limit in milliseconds or duration syntax (`500ms`, `30s`, `2m`) for progress watchdogs when no specific variable applies. |
| `CALIPER_ACP_SILENCE_MS` | `string` | `30000` | Sets the silence limit in milliseconds or duration syntax for ACP setup requests and before the side chat marks a turn `STALLED`. |
| `CALIPER_MCP_SILENCE_MS` | `string` | `30000` | Sets the silence limit in milliseconds or duration syntax for Caliper MCP loopback HTTP requests while no socket bytes progress. |
| `CALIPER_QUERY_SILENCE_MS` | `string` | `30000` | Sets the silence limit in milliseconds or duration syntax for workspace database queries while no rows or DuckDB progress arrive. |
| `CALIPER_PROBE_SILENCE_MS` | `string` | `30000` | Sets the silence limit in milliseconds or duration syntax for `caliper-agent probe` child runs and streamed token reads. |
| `CALIPER_PROBE_HEARTBEAT` | `bool` | `0` | Emits rate-limited `[probe]` progress lines on standard error during `caliper-agent probe` when equal to `1`. |
<!-- END generated env host -->

On Linux and macOS, Caliper App reads `HOME` (on Windows, `USERPROFILE`) to shorten paths in the Event Log and find the app-data folder.

Caliper does not read `CALIPER_API_TOKEN`. The shell examples in [Caliper API](../agents/http-api.md#worked-examples) use this name for your session token. Copy the token from the startup line of Caliper App into your shell, or read it from the file that you gave with `--api-token-file`, to run script commands without review ([Token File](../agents/http-api.md#token-file)). Caliper never writes that token to a file.

## Renderer Variables

<!-- BEGIN generated env renderer -->
<!-- Generated by scripts/registry.py from registry/env.toml; do not edit by hand. -->
| Variable | Type | Default | Summary |
|---|---|---|---|
| `CALIPER_RENDERER` | `string` | Unset | Refuses `gl` because Caliper removed OpenGL ([No Fallback Renderer](../instruments/rendering.md#no-fallback-renderer)). Any other value selects Metal or Vulkan. |
| `CALIPER_VULKAN_NO_DIRECT` | `bool` | Unset | Disables the [direct path](../development/platform-and-memory.md#direct-image-path) when present, and Vulkan tensor updates use the buffer path. |
| `CALIPER_VULKAN_STATS` | `bool` | Unset | Causes the Vulkan renderer to print frame times and update counts at shutdown when present. |
| `CALIPER_METAL_STATS` | `bool` | Unset | Causes the Metal renderer to record frame times, GPU times, and copy counters when present ([Copy Counters and Frame Statistics](../instruments/rendering.md#copy-counters-and-frame-statistics)). |
<!-- END generated env renderer -->

## Instrument and Example Variables

<!-- BEGIN generated env examples -->
<!-- Generated by scripts/registry.py from registry/env.toml; do not edit by hand. -->
| Variable | Type | Default | Summary |
|---|---|---|---|
| `CALIPER_HELLO_WORLD_CRASH` | `bool` | Unset | Causes the Hello World example instrument to fault in its frame function to test quarantine. |
| `CALIPER_HELLO_WORLD_INIT_FAIL` | `bool` | Unset | Causes `on_init` in the Hello World example instrument to return false. |
| `CALIPER_EMBED_INSTRUMENTS` | `path` | Unset | Sets the instruments folder that the `embed_host` example passes in `CaliperCoreDesc.instruments_dir`. |
| `CALIPER_EMBED_EXIT_AFTER` | `float` | Unset | Closes the `embed_host` example after the given number of seconds. Offscreen mode defaults to `1` second. |
| `CALIPER_EMBED_OFFSCREEN` | `bool` | `0` | Set to any non-zero value to run `embed_host` with an offscreen canvas and no window. |
| `CALIPER_MNIST_DATA_DIR` | `path` | `~/.cache/caliper/mnist` | Sets the cache folder of the MNIST dataset for the MNIST example script, C++ program, and instrument. |
<!-- END generated env examples -->

## Test Variables

<!-- BEGIN generated env test -->
<!-- Generated by scripts/registry.py from registry/env.toml; do not edit by hand. -->
| Variable | Type | Default | Summary |
|---|---|---|---|
| `CALIPER_HIDDEN` | `bool` | Unset | Runs Caliper App with no visible window, no Dock icon, and no menu bar when equal to `1`, as `--hidden` does. |
| `CALIPER_TEST_RUN` | `bool` | Unset | Marks a process and its children as a test run, and blocks OS app-data access without `CALIPER_DATA_DIR`. |
| `CALIPER_TEST_UI` | `string` | Unset | Sends semicolon-delimited mouse and key steps into the live page or blueprint page of hidden Caliper App. |
| `CALIPER_TEST_BLUEPRINT_UI` | `string` | Unset | Sends semicolon-delimited mouse, key, chat, and frame-capture steps into hidden Caliper App across landing, blueprint, and live pages. |
| `CALIPER_TEST_BLUEPRINT_UI_SHOTS` | `path` | `.` | Sets the output folder for PNG captures that `CALIPER_TEST_BLUEPRINT_UI` writes in hidden runs of Caliper App. |
| `CALIPER_TEST_APPROVALS` | `path` | Unset | Names a line-delimited decision file that approves or denies builder approval cards in hidden Caliper App. |
| `CALIPER_TEST_OLLAMA_URL` | `string` | Unset | Sets the loopback Ollama address that hidden Caliper App probes on first run when no provider is configured. |
| `CALIPER_TEST_OPEN_URL` | `path` | Unset | Names the output file where hidden Caliper App writes a browser viewer URL in place of a real browser launch. |
| `CALIPER_COMMAND_SCRIPT` | `path` | Unset | Names a JSON Lines file of builder commands that hidden Caliper App or `caliper shot` runs when the workspace opens. |
| `CALIPER_COMMAND_RESULTS` | `path` | Unset | Names the JSON Lines file where hidden Caliper App or `caliper shot` writes one result per `CALIPER_COMMAND_SCRIPT` command. |
| `CALIPER_AGENT_OFFLINE` | `bool` | Unset | Blocks Caliper AI and Caliper Py from non-loopback model or network requests when non-empty and not `0`. |
| `CALIPER_AGENT_TEST_SCRIPT` | `path` | Unset | Names a JSON reply script for Caliper AI in place of a live model provider in hidden test runs. |
| `CALIPER_AGENT_CONFORMANCE` | `path` | Unset | Names the `caliper-agent-conformance` executable for `src/builder/agent/tests/test_conformance.py`. When unset or absent, pytest skips that suite. |
| `CALIPER_CONFORMANCE_REAL` | `bool` | Unset | Permits `caliper-agent-conformance --real` to call a hosted model provider when equal to `1` outside CTest, pytest, and offline mode. |
| `CALIPER_ACP_HARNESS` | `path` | Unset | Names the `caliper-acp-harness` executable for `src/builder/agent/tests/test_harness_e2e.py`. When unset or absent, pytest skips that test. |
| `CALIPER_ACCEPTANCE_PYTHON` | `path` | Unset | Names the Python interpreter with PyTorch and Caliper Py for acceptance and runner test suites. |
| `CALIPER_BUILDER_TEST_APP` | `path` | Unset | Names the `caliper` executable for the Caliper MCP test in `src/builder/mcp/tests/test_app_e2e.cpp`. |
| `CALIPER_BUILDER_TEST_PYTHON` | `path` | Unset | Names the Python interpreter with NumPy, PyArrow, and Caliper AI dependencies for builder CTest suites. |
| `CALIPER_BLUEPRINT_TEST_DUMP` | `path` | Unset | Sets the output folder where blueprint runtime tests write PNG images of drawn panels for inspection. |
| `CALIPER_HISTORY_MEASURE` | `string` | Unset | Enables the step-history memory benchmark in `src/builder/session/tests/test_step_history.cpp`. Value `medium` uses 512 by 4096, and other values use 256 by 1024. |
| `CALIPER_INTERPRET_PYTHON` | `path` | Unset | Overrides the Python interpreter path for interpretation cases in `src/host/runner/tests/test_model_runner.cpp`. |
| `CALIPER_RUNNER_TEST_TMP` | `path` | Unset | Overrides the temporary workspace root for `caliper_runner_tests` in place of the compile-time build folder. |
| `CALIPER_REQUIRE_GPU` | `bool` | Unset | Turns test skips without a GPU into test failures when equal to `1`. |
| `CALIPER_REQUIRE_WEB_VIEWS` | `bool` | Unset | Fails wheel builds and `python/tests/test_assets.py` when equal to `1` and WebAssembly assets are absent. Value `0` turns CI errors into warnings. |
| `CALIPER_TEST_RENDERER_FAIL` | `bool` | Unset | Causes Metal or Vulkan renderer startup to fail before device initialization when equal to `1`, for refusal tests on GPU machines. |
| `CALIPER_TEST_CALIPER_EXE` | `path` | Unset | Names the `caliper` executable that C++ and Caliper Py tests launch. When unset, those tests skip. |
| `CALIPER_TEST_PRODUCER_EXE` | `path` | Unset | Names the `caliper-attention-producer` executable that live integration tests launch alongside Caliper App. When unset, live tests skip. |
| `CALIPER_TEST_LIVE_POSIX_EXE` | `path` | Unset | Names the `caliper_live_posix_tests` executable that the CUDA cases of `python/tests/test_live_session.py` launch as a CPU session reader. |
| `CALIPER_TEST_INSTRUMENTS` | `path` | Unset | Names the folder of built test instruments that app integration tests pass to Caliper App. When unset, those tests skip. |
| `CALIPER_TEST_INFERENCE_HOLD` | `path` | Unset | Names a sentinel file that pauses `src/host/runner/tests/inference_probe.py` until the native runner test deletes that file. |
| `CALIPER_TEST_MODES_SHOTS` | `path` | Unset | Sets the output folder where `src/host/builder/tests/test_chat_app.cpp` copies mode-capture PNG screenshots from its agent-modes case. |
| `CALIPER_TEST_MODES_SIZE` | `string` | `960x600` | Sets the `WxH` window size for the agent-modes case in `src/host/builder/tests/test_chat_app.cpp`. |
| `CALIPER_TEST_SHOTS` | `path` | Unset | Sets the output folder where `caliper_live_views_tests`, `caliper_builder_app`, and `tests/test_app_live.cpp` write PNG screenshots. |
| `CALIPER_TEST_UPDATE_GALLERY` | `bool` | `0` | Set to `1` to regenerate the reference PNG images in `tests/gallery/` across `caliper_blueprint_runtime_gpu`, `caliper_blueprint_runtime_gpu_gallery`, and `caliper_blueprint_runtime_gpu_exemplars`. |
| `CALIPER_TEST_WINDOW` | `string` | Unset | Sets the `WxH` window size that `caliper_builder_app` and `tests/test_app_live.cpp` pass to `CALIPER_WINDOW_SIZE`. |
| `CALIPER_TEST_UI_CLOCK` | `bool` | Unset | Uses a fixed UI clock in functional tests when equal to `1`. |
| `CALIPER_TEST_NO_WINDOW` | `bool` | Unset | Skips `python/tests/test_window_real.py` when equal to `1`, for machines without a desktop window server. |
| `CALIPER_TEST_ARTIFACTS` | `path` | Unset | Sets the output folder where `python/tests/test_widget.py` saves Jupyter widget screenshots in place of a temporary folder. |
| `CALIPER_E2E_OUT` | `path` | Unset | Sets the folder where the notebook kernel in `python/tests/test_widget.py` writes stream metadata and test handoff files. |
| `CALIPER_SCENE_CAPTURE_DIR` | `path` | Unset | Sets the output folder where `python/tests/test_scene_app.py` saves `scene-view-app.png` and `scene-view-update.png`. When unset, it writes nothing. |
| `CALIPER_WATCH_TIMING` | `bool` | Unset | Enables the `caliper.watch()` throughput benchmark in `python/tests/test_watch.py` when equal to `1`. When unset, pytest skips that test. |
| `CALIPER_WATCH_STEPS` | `int` | `3000` | Sets the step count per run for the `caliper.watch()` throughput benchmark in `python/tests/test_watch.py`. |
| `CALIPER_BENCH_KEEP_RAW` | `bool` | Unset | Writes Caliper Viewer logs and latency samples from `python/bench/bench_live.py` into `S-raw-*.txt` files in the benchmark results folder when non-empty. |
| `CALIPER_BENCH_GRID` | `int` | `0` | Overrides the loss-landscape grid resolution per side in `python/bench/bench_landscape.py`. Value `0` keeps the notebook default of 41. |
| `CALIPER_NOTEBOOK_STEPS` | `int` | Unset | Overrides the step limit for notebooks in `python/bench/bench_landscape.py` and `examples/mnist/train.ipynb`. |
| `CALIPER_TEST_FORCE_NO_GPU` | `bool` | Unset | Makes GPU test suites behave as if no GPU device exists when equal to `1`. |
| `CALIPER_TEST_INSTRUMENT_DIR` | `path` | Unset | Runs the headless acceptance case in `caliper_tests` on the built instruments in this folder. When unset, that case skips. |
| `CALIPER_GFX_RECORD` | `path` | Unset | Writes texture reference hashes and transfer facts from `caliper_gfx_texture_tests` to this file. |
| `CALIPER_GFX_REFERENCES` | `path` | `tests/gfx/references/texture_path.txt` | Names the texture reference file that `caliper_gfx_texture_tests` reads in place of `tests/gfx/references/texture_path.txt`. |
| `CALIPER_GFX_CAPTURE_DIR` | `path` | Unset | Sets the output folder where `caliper_gfx_tests`, `caliper_gfx_views_tests`, and `caliper_gfx_texture_tests` write PNG readback captures. When unset, they write nothing. |
| `CALIPER_GFX_POINTS_CASES` | `string` | Unset | Filters `caliper_gfx_views_tests` to run only points-view cases whose names contain this substring. |
| `CALIPER_GFX_POINTS_BENCH` | `bool` | Unset | Runs the points-view benchmark in `caliper_gfx_views_tests` at 100,000, 1,000,000, and 4,000,000 points when present. When absent, it returns immediately. |
| `CALIPER_GFX_LAYER_BENCH` | `bool` | Unset | Runs the 1,000-draw CPU encode benchmark in `caliper_gfx_tests` on the record backend and Metal when present. When absent, it returns immediately. |
| `CALIPER_GFX_SCENE_VIEW_BENCH` | `bool` | Unset | Runs the 512 by 512 demo scene and mesh-update benchmark in `caliper_gfx_tests` when equal to `1`. If not `1`, it returns immediately. |
| `CALIPER_GFX_CMAP_BENCH` | `bool` | Unset | Runs the GPU colormap benchmark in `caliper_gfx_tests` on 1,024 by 1,024 and 2,048 by 2,048 heatmaps when present. When absent, it returns immediately. |
| `CALIPER_GFX_CMAP_BENCH_SAMPLES` | `int` | `40` | Sets the sample count per pass for the `CALIPER_GFX_CMAP_BENCH` benchmark in `caliper_gfx_tests`. |
| `CALIPER_CMAP_BENCH` | `bool` | Unset | Runs the colormap-key derivation and cache-hit benchmark in `caliper_tests` when present. When absent, that case returns immediately. |
| `CALIPER_SLOW_TESTS` | `bool` | Unset | Runs the `slow` CTest targets `caliper_colormap_exhaustive` and `caliper_colormap_gpu_exhaustive` when equal to `1`. When unset, both exit with code 77. |
| `CALIPER_TEST_THREADS` | `int` | `6` | Sets the CPU thread count for `caliper_colormap_exhaustive` and `caliper_colormap_gpu_exhaustive`, from 1 to 6. |
| `CALIPER_EXHAUSTIVE_RANGES` | `int` | Unset | Limits `caliper_colormap_exhaustive` to its first N ranges for quick memory checks. A partial run always fails. |
| `CALIPER_GPU_EXHAUSTIVE_CHUNKS` | `int` | `256` | Limits `caliper_colormap_gpu_exhaustive` to its first N of 256 chunks for quick memory checks. A partial run always fails. |
| `CALIPER_VIEWS_REFERENCE` | `path` | Unset | Names a folder of reference PNG images that `web/test/wasm.spec.ts` in Caliper JS compares byte-for-byte against fixed views. |
| `CALIPER_VIEWS_COMPAT` | `bool` | Unset | Requests a compatibility-mode WebGPU device on every WebAssembly view mount in `web/test/wasm.spec.ts` when equal to `1`. |
| `CALIPER_COLORMAP_CASES` | `path` | Unset | Names the case file from `caliper_colormap_cases` for `web/test/colormap.spec.ts`, `web/test/shaders.spec.ts`, and `web/test/wasm.spec.ts`. When unset, colormap cases skip. |
<!-- END generated env test -->

`ctest` runs every test binary that opens the stores, and every command-line test, with `CALIPER_DATA_DIR` on a folder in the build tree. See [Testing](../development/testing.md) for how the GPU skip variables behave.

`caliper_live_views_tests` sets `CALIPER_METAL_STATS` (under [Renderer Variables](#renderer-variables)) to check frame statistics. `python/bench/bench_show.py` also sets `CALIPER_METAL_STATS` for its window-mode rows on the offscreen canvas. `tools/shaders/generate.py` reads `CARGO_TARGET_DIR` as the build folder for the shader translator driver in place of `tools/shaders/naga-driver/target/`.

## Python Variables

<!-- BEGIN generated env python -->
<!-- Generated by scripts/registry.py from registry/env.toml; do not edit by hand. -->
| Variable | Type | Default | Summary |
|---|---|---|---|
| `CALIPER_SESSION` | `bool` | `1` | Set to `0` to prevent the first view call from automatic live-session creation. |
| `CALIPER_VIEWER` | `path` | Unset | Sets the `caliper-viewer` executable path in place of the binary inside Caliper Py. |
| `CALIPER_PY_LOG` | `bool` | `0` | Set to any non-zero value to echo diagnostic lines from the in-process core of the Caliper C++ view part to stderr. |
| `CALIPER_PY_LIVE_APPLY` | `bool` | `1` | Set to `0` to route heatmap and image snapshots through the direct tensor path of the Caliper C++ view part instead of `live_apply`. |
| `CALIPER_WEB_DIR` | `path` | Unset | Sets the asset folder of Caliper JS in place of `caliper/_web/` for `serve()`, widgets, and Caliper App. |
| `CALIPER_HUB_URL` | `string` | Unset | Sets the local `ws://` stream URL or `http://` viewer link for `caliper.connect()` instead of `hub.json`. Settings file: `hub.json: stream_url, url`. |
| `CALIPER_NETIO` | `bool` | `1` | Set to `0` to force the pure-Python sender for the Caliper Net wire protocol instead of native `caliper._netio`. |
| `CALIPER_FEATURE_INDEX` | `path` | Unset | Sets the path of the feature index for hosted interpretability runs in place of dictionary auto-resolution. |
| `CALIPER_PRESET_MANIFEST` | `path` | Unset | Sets the path of the JSON intervention manifest that registers preset actions in hosted inference. |
| `CALIPER_FIXTURE_DISPLAY_MPS` | `bool` | `0` | Set to `1` to copy `tiny-lm` CPU tensors onto MPS for display in hosted inference. |
| `CALIPER_PROBE_SILENCE_S` | `string` | `30` | Sets the silence limit in seconds or duration syntax for `caliper-agent probe` requests between streamed tokens. |
<!-- END generated env python -->

`CALIPER_DATA_DIR` (under [Host Variables](#host-variables)) also sets the data folder for an in-process window or offscreen canvas when you omit the `data_dir` argument. Without either value, Caliper Py uses a private temporary folder. See [Caliper Py Reference](../python/caliper-lib-api.md) for the calls themselves.

## Memory Budget Variables

These expert variables override the default memory budgets and pressure level across Caliper App, the hub, and Caliper Py.

<!-- BEGIN generated env memory -->
<!-- Generated by scripts/registry.py from registry/env.toml; do not edit by hand. -->
| Variable | Type | Default | Summary |
|---|---|---|---|
| `CALIPER_HISTORY_BUDGET` | `string` | Unset | Overrides the byte budget for step history. The default is 2 percent of physical RAM with a 768 MiB floor. |
| `CALIPER_WS_QUEUE_BYTES` | `string` | Unset | Overrides the byte limit for a WebSocket send queue. The default is 1 percent of physical RAM with a 512 MiB floor. |
| `CALIPER_HUB_QUEUE_BYTES` | `string` | Unset | Overrides the send-queue byte limit per hub connection. The default is 0.5 percent of physical RAM with a 160 MiB floor. |
| `CALIPER_HUB_RETAINED_BYTES` | `string` | Unset | Overrides the byte budget for retained hub data. The default is 2 percent of physical RAM with a 1 GiB floor. |
| `CALIPER_ACP_QUEUE_BYTES` | `string` | Unset | Overrides the outbound byte limit for ACP JSON-RPC messages. The default is 0.2 percent of physical RAM with a 64 MiB floor. |
| `CALIPER_CONTROL_QUEUE_BYTES` | `string` | Unset | Overrides the byte limit for the producer control queue. The default is 0.1 percent of physical RAM with a 16 MiB floor. |
| `CALIPER_KEEP_BYTES` | `string` | Unset | Overrides the byte limit for kept checkpoints of a managed run. The default is 2 percent of physical RAM with a 1 GiB floor. |
| `CALIPER_PROGRAM_OUTPUT_BYTES` | `string` | Unset | Overrides the byte limit for deferred program outputs. The default is 0.2 percent of physical RAM with a 64 MiB floor. |
| `CALIPER_INTERP_MEMORY_BUDGET` | `string` | Unset | Overrides the byte budget of `MemoryGuard` in `caliper.interp` ([Interpretability Memory Budgets](../development/platform-and-memory.md#interpretability-memory-budgets)). |
| `CALIPER_MACHINE_RAM_BYTES` | `string` | Unset | Overrides detected physical RAM in bytes across Caliper App and Caliper Py for testing and diagnosis. |
| `CALIPER_GPU_MEMORY_BYTES` | `string` | Unset | Overrides detected active GPU memory capacity in bytes across Caliper App and Caliper Py for testing and diagnosis. |
| `CALIPER_MEMORY_PRESSURE_OVERRIDE` | `string` | Unset | Forces the memory-pressure level to `normal`, `warning`, or `critical` for tests and diagnosis. |
<!-- END generated env memory -->

## Progress Watchdog Variables

Progress watchdogs across Caliper App, Caliper MCP, workspace database queries, and Caliper AI default to 30 seconds (three 10-second heartbeat intervals of the Caliper Net wire protocol). Each watchdog resets when output, tokens, or protocol events arrive. See `CALIPER_WATCHDOG_SILENCE_MS`, `CALIPER_ACP_SILENCE_MS`, `CALIPER_MCP_SILENCE_MS`, `CALIPER_QUERY_SILENCE_MS`, and `CALIPER_PROBE_SILENCE_MS` under [Host Variables](#host-variables), and `CALIPER_PROBE_SILENCE_S` under [Python Variables](#python-variables).

## Startup Log Lines

The `caliper` executable writes these to stderr and, for the renderer, to the Event Log.

| Line | Meaning |
|---|---|
| `[renderer] metal` or `[renderer] vulkan` | The backend that initialized. |
| `caliper: the Vulkan renderer could not start (<reason>), and there is no fallback renderer until the WebGPU fallback through Dawn lands` | The platform's backend failed to start, for example when there is no Vulkan driver, and the app exits with 1 (Metal on macOS). [No Fallback Renderer](../instruments/rendering.md#no-fallback-renderer) gives the other refusals. |
| `[autolaunch] <id>` | `CALIPER_AUTOLAUNCH` matched an instrument and launched it. |

On Windows the Vulkan renderer reports how each tensor update traveled. Each distinct message prints once, as `[vulkan] device path: <message>`:

| Message | Meaning |
|---|---|
| `CUDA interop OK — zero-copy (kernel reads the tensor, writes the image)` | The CUDA kernel wrote the update straight into the Vulkan image. |
| `import path OK — zero-copy (imported allocation in place)` | The renderer used an imported allocation in place, with no copy. |
| `tensor not CUDA-resident`, `external-memory interop unavailable`, `dtype not f32/u8`, `CUDA context init failed` and similar | The update took the CPU-staged or buffer path, and the message gives the reason. The fallback is not an error. See [Design Decisions](../introduction/architecture.md#design-decisions). |
| `direct image: exportable image failed, using the buffer path` | The direct path could not be set up, and updates use the buffer path. |

Other host lines carry a tag: `[jobs]`, `[ui]`, `[metrics]`, `[artifacts]`, `[data]`, `[duckdb]`, `[live]` and `[session]`. A program that embeds the core through the Caliper C++ view part receives its own `renderer: <name>` line through `log_fn`, and instrument log lines tagged `[instrument] `.

Caliper App finds the device that `caliper.device.v1` reports at startup: Metal on Apple, and the CUDA driver interface elsewhere. See [`caliper.device.v1`](../instruments/services/caliper-device-v1.md).
