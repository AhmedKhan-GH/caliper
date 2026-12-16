# Data Flow and Threads

Caliper coordinates three concurrent runtime pipelines across Caliper App, agent sidecars, Caliper Py model runs, and Caliper Web. Each pipeline separates GPU rendering and UI interaction from slow I/O and model compute. Explicit thread ownership rules and narrow locks prevent frame stalls and Python GIL contention.

## Live View, Scene, and Piece Pipeline

Live instrumentation starts in the user's Python script when it calls `caliper.show()`, `caliper.watch()`, `caliper.scene()`, or `caliper.step()`. `python/caliper/_adapter.py` (`TorchAdapter` and `StepMarks`) implements the PyTorch boundary. It exports contiguous tensors through DLPack without copies and installs forward and gradient hooks. On MPS, it records `torch.mps.Event` marks so the runtime measures step latency without a stall on the training queue.

When a viewer installs a GPU program or piece derive half, `python/caliper/_programs.py` loads `caliper._producer` (`python/src/_producer.mm` over `src/host/producer/`) on demand. At each due step under the adaptive cadence, the producer runtime waits on the step mark and runs WGSL passes on its own queue. It then waits for completion and hands output resources to the publish path.

Snapshots, series chunks, scene updates, and piece resources leave Python over one of two transports. On the local shared-memory route, `python/caliper/_ring.py` (`SnapshotRing`) writes tensor data into shared-memory slots mapped by `caliper._live`. On the network route, `python/caliper/_net_ring.py` (`NetRing`) stages asynchronous copies into pinned host memory. The `caliper.net` pump thread polls GPU completion events and hands finished payloads to `python/src/_netio.cpp`. That native sender encodes and transmits the Caliper Net wire protocol (version 3.2) frames over loopback WebSockets on a C++ thread that never acquires the Python GIL.

On the viewer side, frames travel either directly from the producer or through `Hub` in `src/host/net/` (`hub.cpp`, `hub_flow.cpp`, `hub_scene.cpp`). The hub shares snapshot payloads across viewers without per-viewer copies and enforces latest-wins flow control per subscription. It keeps scene resource bundles intact before it drains other frames. Inside the app, `NetSource` (`src/host/live/live_net_source.h`) copies wire payloads into a four-slot ring of shared-storage Metal buffers, while `ShmSource` (`src/host/live/live_session.cpp`) reads shared-memory slots directly.

On the frame thread, `SceneView` (`src/host/live/live_scene.h`) updates `SceneTree`, and `ScenePieces` (`src/host/draw/scene_pieces.h`) maps scene batches and overrides to library pieces. `DrawRuntime` (`src/host/draw/draw_runtime.h`) then composes and submits WGSL passes, and `caliper_gfx::Backend` (`src/host/gfx/gfx.h`) renders Metal pixels. Caliper JS decodes the same wire protocol (version 3.2) stream in `web/wasm/` (`caliper_wire`, `caliper_view_layer`) for WebGPU or in `web/src/protocol/` for Canvas 2D views.

## Command and Blueprint Pipeline

Interactive edits, queries, and automation flow through one typed command pipeline regardless of origin. Four clients submit commands: external agents through Caliper MCP (`caliper-mcp`), Caliper AI (`caliper-agent`), user-installed ACP agents in `SideChat`, and direct gestures in `BuilderPane` (`src/host/builder/builder_pane.h`). Remote and sidecar clients send Caliper API `POST /v0/commands/{name}` requests to `ApiServer` (`src/host/api/api_server.h`) over loopback `127.0.0.1`. `ApiServer` binds each bearer token to a fixed origin (`api`, `mcp`, `agent`, or `viewer`) and ignores any client-supplied origin header. It also validates `Host` and `Origin` headers, enforces a 1 MiB body cap, and holds `mcp` and `agent` commands that need user approval.

`ApiServer` and UI panels push invocations into `CommandQueue` (`src/builder/include/caliper_builder/commands/queue.h`). Once per frame, `AppSession::frame()` (`src/host/builder/app_session.cpp`) drains queued commands inside a 4 ms time budget and a 256-command cap. It runs at least one command per frame so the queue always advances. Fast commands run on the frame thread against `caliper_builder::Session` (`src/builder/session/session.cpp`), which updates the open blueprint, stacked preview, event ring, undo history, and journal. Slow file or query commands (`data.import`, `data.query`, `loader.run`, and `loader.create` or `loader.update` with `run = true`) dispatch to the `JobSystem` worker thread. While `worker_busy()` is true, the frame thread skips the queue, registry, store, and catalog so frame display never waits on DuckDB or file I/O.

Rendered instruments read resolved data from `Session` on two display paths. Inside the app, `BlueprintRuntime` (`src/host/blueprint_runtime/blueprint_runtime.h`) checks panel generations on the frame thread and resolves changed panels once. It then prepares bounded geometry and draws all primitives and scene piece overrides natively in ImGui, ImPlot, and `caliper_gfx`. In a browser, `GET /v0/blueprint` serves the embedded `blueprint.html` bundle under a restricted `viewer` token that allows only `blueprint.get`, `instrument.list`, and `panel.data`. `src/builder/session/panel_data_viewer.cpp` serializes bounded panel data, control states, piece instances, and base64-encoded published resources for `web/src/blueprint/` on Canvas 2D and WebAssembly WebGPU surfaces.

## Hosted Runs and Interpretability RPC

`ModelRunner` and `RunConnection` (`src/host/runner/`) manage out-of-process training scripts and hosted inference runs (`python/caliper/interp/_hosted.py`). When `run.start` or `run.stop` runs on the frame thread, `ModelRunner` spawns or signals the child process without a wait on process I/O. The Training Debugger adds run forks. Until then, `run.fork` refuses. The handler returns immediately in `starting` or `stopping` state. The background runner thread watches for `<run dir>/link.txt` and opens a dedicated `RunConnection` WebSocket with capability `controls`. It subscribes to series views for `run:<id>/<view>` catalog sources and asks the app to attach on the next frame.

```mermaid
sequenceDiagram
    participant Client as "Agent or UI Client"
    participant Session as "Session and RunControl"
    participant Link as "RunConnection and Hub"
    participant Controls as "Python Controls"
    participant Service as "InterpretationService"
    participant Pub as "Publish and Caliper Net"

    Client->>Session: "trace.run or feature.examples"
    Session->>Link: "CONTROL op interpret (<= 256 KiB)"
    Link->>Controls: "Caliper Net wire-protocol CONTROL frame"
    Controls->>Service: "submit() into 32-slot queue"
    Service-->>Controls: "Immediate status queued"
    Controls-->>Link: "CONTROL_REPLY queued (request_id)"
    Note over Service: "Next step or inference boundary on run thread"
    Service->>Service: "Run TransformerLens or circuit-tracer work"
    Service->>Pub: "Verify _WatchLease under _programs._LOCK"
    Pub->>Link: "Publish live:trace.* or live:examples.* atomically"
    Service-->>Controls: "Deferred ok or error (same request_id)"
    Controls-->>Link: "CONTROL_REPLY ok or error"
    Link-->>Session: "Deliver final command output"
```

Interpretability and intervention commands travel over the same run link as ordinary controls without a second socket. Interpretability commands (`feature.dictionary`, `feature.show`, `feature.examples`, `trace.run`, `trace.status`, `trace.read`, `trace.validate`, `patch.sweep`) and intervention commands (`intervene.points`, `intervene.set`, `intervene.clear`, `intervene.list`) enter `Session`. `Session` delegates each call to `RunControl` (`AppRunControl` for the attached script or `ModelRunner::control_of()` for a managed run). That control handle sends `CONTROL` frames over the wire protocol through `RunConnection` or `NetSource` and `Hub`.

Interpretation calls use op `interpret` under capability `interpretation` with a 256 KiB (`262,144` byte) JSON payload cap (`CALIPER_NET_INTERPRET_MAX_BYTES`). `python/caliper/_interpret_protocol.py` also enforces strict limits on string length, list length, depth, and value count. Interventions use op `intervene` under capability `interventions`, while free-text parameters travel under capability `text_params` with a 4,096 UTF-8 byte limit (`CALIPER_NET_PARAM_TEXT_MAX`).

Inside Python, `Controls` (`python/caliper/_controls.py`) routes inbound `interpret` requests to `InterpretationService` (`python/caliper/interp/_service.py`) or `HostedService` (`python/caliper/interp/_hosted_service.py`). `trace.status` returns `ok` immediately from cached state. Every other request enters a bounded 32-slot queue (`interpret.busy` when full) and triggers an immediate `CONTROL_REPLY` with status `queued`. That immediate reply prevents recursive re-entry and keeps model code off network threads. At the next `caliper.step()` checkpoint in training or `HostedInference.boundary()` in hosted inference, `InterpretationService.step()` drains queued items on the run thread.

Before publication, the service opens `_publication_scope` (`python/caliper/interp/_publish.py`), which captures a `_WatchLease` with the active `_programs._WATCH_EPOCH` and model identity. Model computation runs unlocked so long attribution passes or patch sweeps never stall wire threads. When tensors finish, `_publish_many` acquires `_programs._LOCK` briefly and rechecks the watch lease. If the watch changed, `_publish_many` refuses the write with `interpret.watch_changed`. Otherwise it replaces the full tensor group (`live:trace.*`, `live:examples.*`, `live:output.*`, or `live:patch.grid`) atomically. After publication finishes, the service sends one deferred `CONTROL_REPLY` (`ok` or `error`) with the original `request_id`.

## Thread Ownership and Lock Rules

Every thread in Caliper owns a fixed set of objects, and cross-thread handoffs move bounded messages instead of mutable shared state.

The desktop frame thread holds exclusive ownership of `CaliperApp` (`src/main.cpp`), `BlueprintRuntime`, `DrawRuntime`, `SceneView`, `ScenePieces`, `caliper_gfx::Backend`, and `caliper_live::Source`. It executes zero file I/O, network waits, SQL scans, or model waits. Within `caliper_gfx`, only asynchronous GPU completion handlers run on driver threads to record finished serials. `AppSession::frame()` enforces its 4 ms command drain budget on this thread. When `worker_busy()` reports an active `JobSystem` loader task, the frame thread skips session access completely.

Each live UI piece in Caliper App has a worker thread that owns its Luau VM and private UI context. The frame thread sends input and source snapshots, owns the renderer, and replays complete frames. Caliper Web runs live pieces in slices on the main thread of the page. It replays complete frames between slices. Offscreen tools such as `panel.render` and `blueprint.check` run synchronously with a Luau step guard. See [UI Pieces](ui-pieces.md#complete-frames).

Background host threads stay isolated behind narrow mutexes or thread-safe queues. `Hub` runs one asynchronous `poll(2)` loop, and `ApiServer` adds one PNG encoder thread so `capture.frame` never delays the hub or frame loop. `ModelRunner` runs one poll thread and guards its run table with one mutex. Each `RunConnection` belongs exclusively to the runner thread except for thread-safe `wake()`.

Other host subsystems use small dedicated threads for I/O and DuckDB summaries. `AcpClient` runs dedicated JSON-RPC reader, writer, and stderr threads that push `AcpEvent` values into a bounded queue polled on the frame thread. `MetricsCatalog` refreshes DuckDB series summaries on its own thread every 250 ms by default. `NetSource` copies wire snapshots into its four-slot Metal buffer ring on a network thread and takes its slot mutex only across index swaps.

Python streaming separates model execution from network transport to protect throughput and prevent lock inversion. The model run thread executes training steps, `caliper_producer` GPU compute, and `InterpretationService.step()`. The `caliper.net` pump thread waits in `_netio` with the GIL released and wakes briefly to poll `torch.mps.Event` completion and dispatch control messages. The C++ `_netio` thread handles sockets, upgrades, latest-wins frame output, and sends completely without the GIL under one C++ mutex.

Additional daemon threads handle shared-memory publication (`caliper.publish`), control heartbeats (`caliper.controls`), selection detail queries (`caliper.details`), program relays (`caliper.programs`), and POSIX parent-process watch (`python/caliper/_managed.py`). Neither model computation nor WGSL shader compilation (`caliper._producer.prepare`, which releases the GIL) ever holds `_programs._LOCK`. Python acquires `_programs._LOCK` only for brief metadata updates, watch lease checks, and atomic tensor swaps. As a result, the run thread never stalls on network handlers or shader compilation.

| Thread | Owner | Responsibility | Synchronization |
|---|---|---|---|
| Desktop frame thread | `CaliperApp` (`src/main.cpp`) | Window events, ImGui, `BlueprintRuntime`, `SceneView`, `DrawRuntime`, `caliper_gfx::Backend`, 4 ms drain | Single-thread owner, skips session while `worker_busy()` |
| Native UI piece thread | `UiLivePanel` (`src/host/ui_piece/ui_piece_live.cpp`) | Luau VM, private UI context, module load, and draw | Receives input and source snapshots, returns complete frame results |
| Browser page thread | Caliper Web | Browser events, Luau slices, and WebGPU replay | Keeps each private context across slices |
| Host job workers | `JobSystem` (`src/host/job_system.h`) | `data.import`, `data.query`, `loader.run`, instrument `caliper.jobs.v1` tasks | One queued loader job at a time, future delivers result |
| Wire hub thread | `Hub` (`src/host/net/hub.cpp`) | Asynchronous `poll(2)` over WebSocket streams and HTTP endpoints | Single-thread socket owner, thread-safe `respond()` and `stop()` |
| Capture encoder thread | `ApiServer` (`src/host/api/api_server.cpp`) | Off-frame RGBA8 to PNG conversion for `/v0/capture.png` and `capture.frame` | Mutex-guarded capture queue, answers through `Hub::respond()` |
| Model runner thread | `ModelRunner` (`src/host/runner/model_runner.cpp`) | Child process monitor, `RunConnection` I/O, log rotation, series retention | One mutex over run table, `RunConnection` on runner thread |
| Network source thread | `NetSource` (`src/host/live/live_net_source.mm`) | Viewer WebSocket I/O, copies into 4-slot Metal ring, scene queue | Short mutex for slot indices and inbound queues |
| ACP I/O threads | `AcpClient` (`src/builder/acp/jsonrpc.cpp`, `acp_client.cpp`) | Agent stdio reader, writer, and stderr capture | Bounded thread-safe `AcpEvent` queue polled on frame thread |
| Metrics summary thread | `MetricsCatalog` (`src/host/catalog_providers/metrics_catalog.cpp`) | Periodic DuckDB `GROUP BY` summary refresh (250 ms default) | Short summary mutex, frame thread never queries DuckDB |
| Python run thread | User script or `HostedInference` | Training loop, `caliper.step()`, `caliper_producer` passes, `InterpretationService.step()` | Unlocked during model compute, brief `_programs._LOCK` on publish |
| Python pump thread | `caliper.net` (`_net_native.py` or `_net.py`) | Polls MPS completion events, feeds `_netio`, dispatches inbound `CONTROL` frames | Waits in `_netio` without GIL, queues `interpret` via `RLock` |
| Native sender thread | `caliper._netio` (`python/src/_netio.cpp`) | Socket accept, HTTP assets, wire frames, latest-wins snapshot and series sends | GIL-free C++ thread, one mutex per poll round |
| Python helper threads | `_ring.py`, `_controls.py`, `_controls_selection.py`, `_net_programs.py`, `_managed.py` | Shared-memory publish, control heartbeat, selection details, program relay, PID watch | Dedicated locks or queues, never run model forward passes |
