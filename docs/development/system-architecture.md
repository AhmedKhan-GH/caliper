# System Architecture

Caliper operates as a multi-process, multi-language system across five execution surfaces in C++, Objective-C++, Python, TypeScript, WebAssembly, and Rust. Caliper App, Caliper C++, the headless builder, Caliper Py, and Caliper JS cooperate across strict library and process boundaries. Everything that users or agents build stays declarative data rather than native code inside the Caliper App process.

```mermaid
flowchart TB
    subgraph desktop["Caliper App Process"]
        host["Caliper App (src/main.cpp, src/host/)"]
        embed["Caliper C++ View Part (include/caliper/, src/host/embed/)"]
        builder["Headless Builder (src/builder/)"]
        runner["ModelRunner (src/host/runner/)"]
        host --> embed
        host --> builder
        host --> runner
    end

    subgraph agents["Agent Processes"]
        mcp["Caliper MCP (caliper-mcp stdio)"]
        acp["Caliper AI (caliper-agent) or ACP Agent"]
    end

    subgraph pyproc["Python Run Process"]
        py["Caliper Py and Interpretability (python/caliper/)"]
        prod["Producer GPU Runtime (src/host/producer/)"]
        py --> prod
    end

    subgraph instproc["Instrument Host Process (macOS)"]
        insthost["caliper-instrument-host (src/host/instrument_process/)"]
    end

    subgraph browser["Browser Process"]
        web["Caliper JS and WebAssembly (web/src/, web/wasm/)"]
    end

    acp -->|"ACP v1 stdio"| host
    mcp -->|"Caliper API /v0"| host
    acp -->|"Caliper API /v0"| host
    host <-->|"Unix Socket, IOSurface, Arrow IPC"| insthost
    runner -->|"Child Process Contract"| py
    py -->|"Caliper Net wire protocol 3.2 or Shared Memory"| host
    host -->|"Caliper Net wire protocol 3.2 and /v0/blueprint"| web
```

## Execution Surfaces

Five execution surfaces divide window control, embedding, declarative blueprint creation, model execution, and browser rendering into separate components. Each surface owns a narrow responsibility and communicates through Instrument ABI, C interfaces, JSON schemas, or Caliper Net wire-protocol frames.

### Caliper App

Caliper App lives in `src/main.cpp` and `src/host/` and compiles into the `caliper` executable. It owns the GLFW window, Metal or Vulkan renderer, ImGui and ImPlot contexts, DuckDB stores, instrument loader, and frame loop. It also runs Caliper API (`src/host/api/`) and the Caliper Net hub (`src/host/net/`). The app displays instruments written in C++, live streams, and instruments written as blueprints on dedicated pages. On macOS, Caliper App runs each library instrument in a separate `caliper-instrument-host` process (`src/host/instrument_process/`). It links neither LibTorch nor the CUDA toolkit and holds zero model weights, tokenizers, or sparse dictionaries.

### Caliper C++ View Part

The Caliper C++ view part lives in `include/caliper/` and `src/host/embed/` and builds as static `libcaliper` and shared `caliper_embed`. It exposes the instrument loader, service registry, `HostRenderer`, tensor bridge, and typed live views without a host window. Public C headers in `include/caliper/embed.h`, `include/caliper/live.h`, `include/caliper/live_views.h`, and `include/caliper/live_net.h` define this interface. Its shared-memory core (`src/host/live/live_session.cpp` and `src/host/live/live_client.cpp`) builds as one portable POSIX layer on macOS and Linux. Caliper App (`caliper`), `caliper-instrument-host`, Caliper Viewer (`caliper-viewer`), `examples/embed_host`, and Caliper Py (`caliper._native`) all embed this same core.

### Headless Builder

The headless builder lives in `src/builder/` and implements declarative blueprints, data loaders, source catalogs, commands, undo history, journals, approvals, and stacked previews. It also ships the ACP client (`src/builder/acp/`), Caliper MCP (`caliper-mcp`), and Caliper AI (`caliper-agent`). Every interactive surface drives one shared command table of 97 typed commands through `caliper_builder::Session`. The builder pane, side chat, Caliper AI, and external Model Context Protocol clients share one journal, one undo stack, and one review gate. `src/builder/` configures either inside the root build (`CALIPER_WITH_BUILDER=ON`) or standalone against DuckDB without any window or graphics backend.

### Caliper Py Runtime

Caliper Py lives in `python/caliper/`, `python/caliper/interp/`, and `src/host/producer/` inside the user's training or inference process. Calls such as `caliper.show()`, `caliper.watch()`, `caliper.scene()`, and `caliper.step()` publish live tensors, series, scenes, controls, and interventions over shared memory or the wire protocol (version 3.2). `caliper_producer` loads lazily as `caliper._producer` on the first GPU program or piece installation. It creates a headless `caliper_gfx::Backend` on the tensor's Metal device with its own command queue. It imports PyTorch tensors in place through DLPack without copies and runs WGSL derive passes under an adaptive overhead cadence. Three independent checks enforce read-only access to model tensors: Naga WGSL validation, binder reflection checks, and read-only `ExternalBuffer` guards in `caliper_gfx`.

The interpretability runtime in `python/caliper/interp/` connects live instruments to `transformer-lens`, `circuit-tracer`, and `sae-lens` on the model device. `Backend` loads `HookedTransformer` or `TransformerLensReplacementModel` checkpoints with weight fold and center flags disabled so forward logits match reference outputs. `DictionaryView` wraps `TranscoderSet` and `SAE` dictionaries with lazy decoder lookup, while `FeatureIndex` reads prebuilt disk indexes or queries live examples. `Tracer` delegates attribution and graph trim steps directly to `circuit-tracer` and publishes fixed-capacity graph tensors under `live:trace.*`. `Output` compares baseline and intervened token distributions and generates greedy continuations, while `python/caliper/interp/_hosted.py` runs complete interactive inference loops under `ModelRunner`.

### Caliper JS and WebAssembly Views

Caliper JS spans TypeScript sources in `web/src/` and an Emscripten WebAssembly project in `web/wasm/`. `web/wasm/` compiles the shared C++ live view, scene core, wire codec, and `DrawRuntime` sources into `caliper-views.wasm` over WebGPU. Native Metal and browser WebGPU thus render identical WGSL pieces from one source tree. TypeScript modules in `web/src/` provide `<caliper-view>`, `<caliper-controls>`, Jupyter anywidgets, the standalone browser page, and the `/v0/blueprint` instrument page. Those modules also render Canvas 2D fallback views when a browser lacks WebGPU.

## Library Boundaries

Strict build-time dependency rules keep headless components portable and prevent circular includes across the C++ tree. CMake target structure, header placement, and automated repository checks enforce every boundary.

The first rule separates the headless builder from Caliper App. Code under `src/builder/` never includes or links anything under `src/host/`. Bridge directories under `src/host/` adapt the headless session to desktop windows and host services. `src/host/builder/` drives `Session` and approval cards in ImGui, and `src/host/blueprint_runtime/` draws blueprints natively. `src/host/catalog_providers/` exposes live streams and stores, `src/host/api/session_gateway.cpp` serves HTTP commands, and `src/host/runner/` implements `ModelRunner`.

The second rule orders internal headers inside `src/host/` into a strict directed acyclic graph with zero directory cycles. Foundation layers (`gfx`, `scene`, `renderer`, `net`, `api`) never include application layers (`pages`, `builder`, `live`, `blueprint_runtime`, `embed`). Within the core library graph, `caliper_host_lib` stays free of any renderer so headless unit tests link it without a GPU. The graphics layer `caliper_gfx` and scene core `caliper_scene` compile under both native C++17 and Emscripten WebAssembly.

The third rule isolates instruments written in C++ and platform headers. External C++ instruments link only `sdk/include/` and the UI stack, while `include/caliper/embed.h` stays off the instrument include path. `scripts/check_host_names_no_instrument.py` fails when any host source in `src/` or `include/` contains an instrument identifier, name, or window title literal. `scripts/check_windows_includes.py` verifies on macOS that every Windows-compiled translation unit excludes POSIX and macOS headers.

| Layer | Allowed Dependencies | Forbidden Dependencies |
|---|---|---|
| `sdk/include/` | C standard headers, Instrument ABI interchange types | `src/`, `include/`, Torch, DuckDB, graphics backends |
| `src/builder/` | `src/builder/include/`, DuckDB, `toml++`, `nlohmann/json`, `include/caliper/live_net.h` | `src/host/`, GLFW, ImGui, Metal, Vulkan |
| `src/host/` foundations (`gfx`, `scene`, `renderer`, `net`, `api`) | `sdk/include/`, `include/`, other foundations without cycles | `pages`, `builder`, `live`, `blueprint_runtime`, `embed` |
| `src/host/` bridges (`builder`, `blueprint_runtime`, `catalog_providers`, `runner`) | `src/builder/include/`, `src/host/` foundations, ImGui | Direct model weights, embedded Python |
| `src/host/producer/` | `src/host/gfx/`, `src/builder/programs/`, `caliper::wgsl` | GLFW windows, ImGui, `libcaliper`, LibTorch C++ binary interface |

## Process Boundaries

Caliper separates host UI rendering, agent work, model computation, and untrusted file loaders into distinct OS processes. Process isolation keeps the app free of model weights, tokenizers, sparse dictionaries, and Python interpreter locks.

| Process | Launcher or Owner | Transport | State Held |
|---|---|---|---|
| `caliper` (Caliper App) | User or Caliper CLI | Window UI, Caliper API on `127.0.0.1`, wire protocol hub | Window, renderer, DuckDB stores, session, live view caches |
| `caliper-instrument-host` (macOS) | `InstrumentLoader` (`src/host/instrument_process/`) | Unix socket, `IOSurface` frames, Arrow IPC service channel | One C++ library instrument, UI contexts, jobs, and Metal device |
| `caliper-mcp` (Caliper MCP) | External agent or side chat | Model Context Protocol JSON-RPC on stdio, loopback HTTP `/v0/commands` | Tool definitions, bearer token, stateless request relay |
| `caliper-agent` (Caliper AI) or ACP agent | `AcpClient` inside `caliper` | ACP v1 JSON-RPC on stdio, loopback HTTP `/v0/commands` | Conversation state, model provider client, scoped tool session |
| Managed training run | `ModelRunner` (`src/host/runner/`) | Wire protocol version 3.2 WebSocket on `127.0.0.1`, `CALIPER_RUN_*` env | PyTorch model, optimizer, checkpoints, `caliper_producer` GPU state |
| Managed inference run | `ModelRunner` (`caliper.interp._entry`) | Wire protocol version 3.2 WebSocket with `interpretation` and `text_params` | TransformerLens model, tokenizer, sparse dictionary, index, tracer |
| Python loader worker | `src/builder/loaders/python_loader.cpp` | Subprocess arguments and temporary Arrow or tensor files | Workspace loader script execution (`python/caliper/loader_host.py`) |
| Caliper JS | Default browser or Jupyter | HTTP `/v0/blueprint`, WebSocket `/v3/stream`, `panel.data` | WebGPU or Canvas 2D surfaces, decoded snapshots, piece resources |

On macOS, `src/host/instrument_process/` runs every C++ library instrument inside a separate `caliper-instrument-host` process. Each child loads one library with `dlopen`, owns its UI contexts, jobs, and Metal device, and sends frames through `IOSurface`. Caliper App owns the metrics, artifact, data, and feed stores and serves them over `caliper_process_services`. A `kqueue` parent watcher exits the child if the app terminates.

`ModelRunner` in `src/host/runner/` manages child run lifetimes for both training scripts (`kind = "script"`) and hosted inference runs (`kind = "inference"`). For a training run, `ModelRunner` launches the workspace Python interpreter on the verified workspace script path. For an inference run, `ModelRunner` launches `python/caliper/interp/_entry.py` with `-E -P -u` flags. That entry point calls `python/caliper/interp/_hosted.py` and loads the requested model and sparse dictionary inside the child process. Every managed child receives `CALIPER_RUN_ID`, `CALIPER_RUN_DIR`, `CALIPER_RUN_LINK_FILE`, `CALIPER_RUN_APP_PID`, and optional parameter, prompt, resume, or intervention variables. Output writes to `<run dir>/output.log` and rotates to `output.log.1` at 8 MiB.

No managed child outlives the app. On POSIX, `child_process_posix.cpp` spawns each child in its own process group, and `python/caliper/_managed.py` runs a parent-watch thread that exits when `CALIPER_RUN_APP_PID` disappears. On Windows, `child_process_win.cpp` assigns each child to a job object that terminates the tree when the app closes. The Training Debugger adds run forks. Until then, `run.fork` refuses. Both training and inference runners keep their fork paths: training forks restore `.pt` model and optimizer states, and inference forks restore `.json` metadata checkpoints with equal resource bindings, prompt text, feature selection, and active interventions.

Agent processes stay isolated from both the app UI and the Python model. Caliper MCP (`caliper-mcp`) runs as a thin stdio server that forwards tool calls to loopback `ApiServer` under the `mcp` token. External ACP chat agents and Caliper AI (`caliper-agent`) speak ACP v1 over stdio to `AcpClient`. External ACP chat agents use their own logins, thus Caliper handles no keys for them. Caliper AI reads provider keys from the OS credential store through child environment variables only. Destructive commands, managed run launches, and reviewed blueprint edits require user approval in the app regardless of which agent process sent them.
