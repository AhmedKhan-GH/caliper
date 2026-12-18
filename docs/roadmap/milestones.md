# Milestones

This page lists the milestones of Caliper's current trajectory, Agent-Built Playground, and the state of each one.

## Progress

| Milestone | Scope | Status | Pull Request |
|---|---|---|---|
| M0, Reconciled Base | Graphics layer, scenes, Caliper Net wire protocol 3.2, picking | Done | [#24](https://github.com/sternbild-org/caliper/pull/24) |
| M1, Agent-Built Instruments | Live scene panels, controls, run control, and events over Caliper MCP in blueprint-based instruments | Done | [#25](https://github.com/sternbild-org/caliper/pull/25) |
| M2, GPU Programs | Agent-written WGSL over live tensors, stages, sandbox, first ablation | Done | [#27](https://github.com/sternbild-org/caliper/pull/27) |
| M3, Instrument Building | Tensor-derived entities, operators, shared state, time cursor, annotations and all control kinds in blueprint-based instruments | Done | [#28](https://github.com/sternbild-org/caliper/pull/28) |
| M4, Hosted Runs | Start, pause, and stop of hosted model runs in Caliper App and through Caliper MCP | Done | [#26](https://github.com/sternbild-org/caliper/pull/26) |
| M5, Programmable Graphics | Pieces with a derive half in the run and a draw half in the viewer, written by the agent, in Caliper App and Caliper Web | Done | [#34](https://github.com/sternbild-org/caliper/pull/34) |
| M6, Graphics Consolidation | Library scene pieces, typed resources, instrument parity, and removal of the built-in draw route | Done | [#42](https://github.com/sternbild-org/caliper/pull/42) |
| M7, Derivation Catalog | Model probes, SAELens and circuit-tracer dictionaries, example indexes, and attribution graphs as library pieces and commands | Done | [#45](https://github.com/sternbild-org/caliper/pull/45), [#51](https://github.com/sternbild-org/caliper/pull/51) |
| M8, Steering and Intervention | Feature steering, scaling, clamping, and activation patching on TransformerLens models | Done | [#51](https://github.com/sternbild-org/caliper/pull/51) |
| M9, UI Piece Runtime | Phases 1 and 2 of Luau UI pieces: strict type checker, sandbox budgets, immediate-mode layout, widgets, ImPlot charts, clipped 2-D canvas, small-tensor images, data, pick, and command bindings, Builder schemas, Caliper MCP tools, and foreign-piece review cards in Caliper App and Caliper JS | Done | [#110](https://github.com/sternbild-org/caliper/pull/110), [#111](https://github.com/sternbild-org/caliper/pull/111), [#113](https://github.com/sternbild-org/caliper/pull/113), [#117](https://github.com/sternbild-org/caliper/pull/117), [#120](https://github.com/sternbild-org/caliper/pull/120), [#122](https://github.com/sternbild-org/caliper/pull/122), [#124](https://github.com/sternbild-org/caliper/pull/124), [#125](https://github.com/sternbild-org/caliper/pull/125), [#128](https://github.com/sternbild-org/caliper/pull/128) |
| M10, Packaged Install | Disk-image and one-command install on Apple Silicon with First-Launch Setup, a draft release, and feature setup | Done | [#118](https://github.com/sternbild-org/caliper/pull/118), [#119](https://github.com/sternbild-org/caliper/pull/119), [#121](https://github.com/sternbild-org/caliper/pull/121), [#123](https://github.com/sternbild-org/caliper/pull/123), [#127](https://github.com/sternbild-org/caliper/pull/127) |
| M11, Live Linked Views | `clicked` boolean fix, same-frame continuous channel from UI pieces to GPU views and the step cursor, GPU views inside a UI piece panel, and Grand Tour of MNIST built by a fresh agent | Done | [#130](https://github.com/sternbild-org/caliper/pull/130), [#132](https://github.com/sternbild-org/caliper/pull/132), [#142](https://github.com/sternbild-org/caliper/pull/142), [#149](https://github.com/sternbild-org/caliper/pull/149), [#169](https://github.com/sternbild-org/caliper/pull/169) |
| M12, Free-Form Drawing and Input | GPU 2-D vector surface for UI pieces (filled shapes, curves, transforms, hit-testing) and a command that runs the model on custom input | Done | [#140](https://github.com/sternbild-org/caliper/pull/140), [#147](https://github.com/sternbild-org/caliper/pull/147), [#153](https://github.com/sternbild-org/caliper/pull/153), [#163](https://github.com/sternbild-org/caliper/pull/163) |
| M13, Caliper C++ | Headless C++ streaming (`Caliper::Caliper`) over local shared memory and wire protocol v3, run control, GPU programs, LibTorch `caliper::watch`, and embedded or offscreen live views (`Caliper::Embed`) in one CMake package | Done | [#141](https://github.com/sternbild-org/caliper/pull/141), [#155](https://github.com/sternbild-org/caliper/pull/155), [#171](https://github.com/sternbild-org/caliper/pull/171), [#173](https://github.com/sternbild-org/caliper/pull/173), [#174](https://github.com/sternbild-org/caliper/pull/174) |
| M14, On-the-Spot Generation | Instrument-design page, examples that are not chart grids, question-only agent briefs, offscreen self-check before first display, UI lint, and fresh agents that build instruments that are not chart grids from new questions | Done | [#178](https://github.com/sternbild-org/caliper/pull/178), [#179](https://github.com/sternbild-org/caliper/pull/179), [#180](https://github.com/sternbild-org/caliper/pull/180), [#192](https://github.com/sternbild-org/caliper/pull/192), [#205](https://github.com/sternbild-org/caliper/pull/205) |
| M16, Stable Diffusion Demo | Demo Manager (started early), and the site hero's demo in Caliper App on a real Stable Diffusion 1.5 run: the U-Net in 3D, cross-attention word attribution, and LoRA fine-tune and fork, as an optional external example in its own repository | Done | [#164](https://github.com/sternbild-org/caliper/pull/164), [#170](https://github.com/sternbild-org/caliper/pull/170), [#209](https://github.com/sternbild-org/caliper/pull/209), [#213](https://github.com/sternbild-org/caliper/pull/213), [#224](https://github.com/sternbild-org/caliper/pull/224), [caliper-stable-diffusion#1](https://github.com/AhmedKhan-GH/caliper-stable-diffusion/pull/1), [caliper-stable-diffusion#2](https://github.com/AhmedKhan-GH/caliper-stable-diffusion/pull/2), [caliper-stable-diffusion#3](https://github.com/AhmedKhan-GH/caliper-stable-diffusion/pull/3), [caliper-stable-diffusion#4](https://github.com/AhmedKhan-GH/caliper-stable-diffusion/pull/4), [caliper-stable-diffusion#5](https://github.com/AhmedKhan-GH/caliper-stable-diffusion/pull/5), [caliper-stable-diffusion#6](https://github.com/AhmedKhan-GH/caliper-stable-diffusion/pull/6), [caliper-stable-diffusion#7](https://github.com/AhmedKhan-GH/caliper-stable-diffusion/pull/7) |
| M17, Saved Instruments | Saved and editable instruments and workspace pieces, opening any built-in exemplar as a saved instrument, undo across restarts (`SPC-41`), one undo step per agent turn (`AGT-20`), and instruments in separate processes (`COR-22`). The beta checks these features on its hallmark instruments | Done | [#240](https://github.com/sternbild-org/caliper/pull/240), [#242](https://github.com/sternbild-org/caliper/pull/242), [#243](https://github.com/sternbild-org/caliper/pull/243), [#244](https://github.com/sternbild-org/caliper/pull/244), [#245](https://github.com/sternbild-org/caliper/pull/245), [#246](https://github.com/sternbild-org/caliper/pull/246), [#247](https://github.com/sternbild-org/caliper/pull/247), [#248](https://github.com/sternbild-org/caliper/pull/248), [#252](https://github.com/sternbild-org/caliper/pull/252), [#254](https://github.com/sternbild-org/caliper/pull/254), [#259](https://github.com/sternbild-org/caliper/pull/259), [#261](https://github.com/sternbild-org/caliper/pull/261) |
| Beta | Three MNIST hallmark instruments (Class Separation, Stroke Evidence, Spatial Robustness), Caliper Web as a second window on the app session, the GB10 remote session from M32 part one, staged loading with views that update in place, the start screen, the Node Editor, a clean install, and the docs | In progress | |
| M15, Custom Interface Layer | Unified `canvas`/`plot`/`scene` vector drawing, host-owned gestures (`drag`, `brush`, `lasso`), same-frame linked hover and selection, `anim` motion, free `ui.area` layout, host-loaded furniture modules, a host loading gate for complete source steps, gesture replay and gallery in `blueprint.check`, exemplar rebuilds, and blueprint format cleanup. The beta continues its loading gate as the staged loading surface | In progress | |
| M27, Responsive App | Kept instrument runtimes, background preparation, a pipeline cache, a finished state for hosted runs, scan jobs, stage model coverage, the start-up path, a latency record, documentation, and founder review. The beta takes in scan jobs that keep the previous complete result and the staged loading surface for project open and run start | In progress | |
| M22, Browser Parity | Everything above in Caliper Web, with parity per component. The beta takes in Caliper Web as a second window on the app session for the hallmark instruments, drawn by the C++ runtime compiled to WebAssembly | In progress | |
| M29, UI Pieces Off the UI Thread | Private piece contexts, replay of complete frames, and Stop and Restart controls for live UI pieces in Caliper App and Caliper Web | Done | [#401](https://github.com/sternbild-org/caliper/pull/401) |
| M28, Browser Session Control | Commands, events, approval cards, and instrument tabs for the browser window that shares the Caliper App session | In progress | |
| M32, Remote Sessions | A person watches and steers a remote training run from Caliper App or Caliper Web. Part one is in the Beta. A person trains the MNIST model with CUDA on an NVIDIA GB10 that runs Linux. On a Mac, the person watches the live run in Caliper App and Caliper Web over an SSH tunnel. After the Beta, part two will let people sign in through a relay and share a link to a training run. | Planned | |
| M23, Training Debugger | Checkpoint policies and pins, restart, rewind, and fork from any recorded step, a tree of all runs and their variants, a parent and its fork side by side, the Runs panel with run start, stop, and fork in both windows, training debugging as parts of the MNIST demo, checkpoint browser (`RUN-10`), import of other trackers' logs (`RUN-12`), and hyperparameter sweep views (`RUN-13`) | Planned | |
| M26, Code Cleanup | In two parts. Part one removes causes of faults: an audit of check scripts and test code (`HYG-13`) and host modules with one direction of dependency. Part two is mechanical: large file splits (`HYG-10`), top-level layout cleanup (`HYG-05`), and fewer overlapping concepts (`HYG-14`) | Planned | |
| M31, GPU Continuous Integration | The full GPU and real-model gate runs in CI on a self-hosted Apple-silicon runner. The local gate runs the full set until CI runs it. The DGX Spark then runs the CUDA suites. Hosted Build jobs report CTest skips for unavailable GPU support with a notice | Planned | |
| M18, Time Axis | Recordings and timelines for any logged data and model tensors: save and reopen a recording, several timelines, and scrubbing across all streams | Planned | |
| M19, Node Editor | The Graph view for blueprint edits in Caliper App | In the Beta | |
| M20, Compiled WebAssembly Modules | Sandboxed Rust, C, or C++ modules compiled to WebAssembly for irregular CPU-heavy work (graph layout, live t-SNE or UMAP, clustering, nearest-neighbour search, computational geometry) in Caliper App and Caliper Web, with a managed `caliper setup` toolchain and cached builds (`SPC-21`) | Planned | |
| M30, Browser Producer | A very small producer that runs in the web page. A small model, such as the MNIST network, trains in the browser on WebGPU with an established library (ONNX Runtime Web training or TensorFlow.js) and sends its tensors to the Caliper Web runtime in the same page, with no Python process and no Caliper App. It is for small models only, and a page without WebGPU shows a recorded run | Planned | |
| M34, Cloud Streaming | Offscreen views from M13, Caliper Web from M22, and the M32 part two relay for production models on commercial GPUs. M34 follows completion of M22. Per-panel data, video, or plain output for consumer devices | Planned | |
| M24, Image Sequences and Training Data | Image grids, sequences, and augmentation preview | Planned | |
| M25, Library Completion | Other shapes as library pieces | Planned | |
| M33, Multimodal Data | Instruments for sound, voice, and other data beyond images and tokens: audio waveforms and spectrograms, speech and voice models, time series and sensor signals, video, point clouds and meshes, graphs, tables, and reinforcement-learning agents in their environments | Planned | |

## Order

The milestones up to M4 ran in the order M0, M1, M4, M2, and M3. Hosted runs came before GPU programs because each later demo starts its own run. M5 through M8 completed in order: programmable graphics, library scene pieces, the derivation catalog, and live steering. M9 (UI Piece Runtime) and M10 (Packaged Install) then completed, and M11 through M14 and M16 followed.

The Beta is the current target. It gathers the work in progress into one result that Caliper can show with confidence: the three MNIST hallmark instruments in Caliper App and in Caliper Web, with staged loading, views that update in place, a start screen, a clean install, and the docs. The Beta takes in parts of M15, M17, M22, M27, and M32, and each of those milestones names its part. Their remaining parts stay planned. The Beta includes M19 (Node Editor). M29 (UI Pieces Off the UI Thread) is complete. M28 (Browser Session Control) is in progress for the Beta.

Part two of M32 (Remote Sessions) comes first after the Beta. M23 (Training Debugger) follows it directly. The fault-causing part of M26 (Code Cleanup) follows the Beta closely. It audits the check scripts and test code and gives the modules of Caliper App one direction of dependency. The rest of M27 then follows, before M18.

M31 (GPU Continuous Integration) follows the Beta closely, alongside part one of M26 (Code Cleanup). M31 adds the full GPU and real-model gate to CI on a self-hosted Apple-silicon runner. The local gate runs the full set until CI runs it. The DGX Spark then runs the CUDA suites. Hosted Build jobs can skip CTest suites when the runner lacks the required GPU support. The CTest summary reports these skips with a notice.

After the Beta, M18 adds recordings and timelines. M20 then adds compiled WebAssembly modules. See [Product Direction](direction.md). M30 (Browser Producer) follows M20. It uses the browser runtime from M28 and the compiled modules from M20. The mechanical part of M26 runs in one quiet period before browser work goes further: large file splits, the top-level layout cleanup, and fewer overlapping concepts. After the rest of M22 (Browser Parity), M34 (Cloud Streaming) comes next. M24 and M25 follow M34.

M33 (Multimodal Data) comes after M24 and M25. Its audio views use the timelines of M18 and the image sequences of M24.

Each milestone ends in a state that works. A milestone is done when the release build is clean, the suites and the browser checks pass, a demo script runs without a person, the docs are written, and a short check shows the result.

## Beta

The Beta is a complete visualization app on one demo, the MNIST network. It has these parts:

- The three hallmark instruments. Class Separation asks in what order the ten digit classes separate while the model trains, after Li, Zhao, and Scheidegger (Distill, 2020). Stroke Evidence asks which strokes of a digit carry the decision of the model, after Zeiler and Fergus (ECCV, 2014). Spatial Robustness asks how small a rotation and shift turns a correct digit into a wrong one, after Engstrom and others (ICML, 2019). Each instrument answers one question with one visual.
- Caliper Web as a second window on the session of Caliper App on the same Mac. The C++ runtime of Caliper App, compiled to WebAssembly, draws each page. One surface is active at a time. Caliper Web needs a browser with WebGPU.
- The remote MNIST session from M32 part one.
- A staged loading surface that shows the current stage of every wait. A view updates in place, never clears between two updates, and resets at once when a new input arrives.
- The start screen, a clean install, and the docs.

The Beta includes parts of five milestones. From M15 it takes the loading gate, which becomes the staged loading surface. From M17 it takes the check of the saved-instrument features on the hallmark instruments. From M22 it takes the second window for the hallmark instruments. From M27 it takes scan jobs that keep the previous complete result and the staged loading surface for project open and run start.

For M32 part one, a person trains the MNIST model with CUDA on an NVIDIA GB10 that runs Linux. On a Mac, the person watches the live run in Caliper App and Caliper Web over an SSH tunnel.

The built-in demo starts its run by itself, and run control means pause, resume, step, hold, and scrub in both windows. The Runs panel with run start, stop, and fork is not part of the Beta.

## Agent-Built Instruments

M1 lets an agent build a live instrument on an active script through Caliper MCP alone. The script needs one line, `caliper.watch(model, optimizer)`. The agent adds a scene panel and controls, and a slider changes the learning rate at the next step after an approval card. A click in the scene returns to the agent as an event.

## Hosted Runs

M4 lets a person or an agent start, pause, and stop a hosted model run. The model runner in Caliper App starts the run. In the Ask and Accept edits modes, a review card shows the script, arguments, and parameters before the run starts.

M23 (Training Debugger) will add run forks, checkpoint policies, restart, rewind, and a tree of runs. The current `run.fork` command returns `run.fork_unavailable` before it creates an approval card. See [Managed Runs](../agents/managed-runs.md#fork).

## GPU Programs

M2 lets an agent write WGSL programs that read live training tensors on the training GPU with no copy. A program writes geometry for a scene entity or pixels for a panel. A sandbox keeps model tensors read-only, stops a program at its time limit and holds it inside a memory budget. Programs run every N steps, so training keeps its speed. The first intervention, an ablation of a module output through a toggle, came in the same milestone.

## Instrument Building

M3 lets an agent turn any tensor of the running model into a visual with no scene code in the script. The `surface` and `path` operators derive geometry on the GPU. Shared state connects the views: a pick in one panel changes another, and a time transport moves one cursor through the recent steps. Annotations, bound text readouts, segmented groups and every control kind complete the interface.

## Programmable Graphics

M5 gives the agent the graphics layer itself, inside the sandbox. The agent declares buffers, textures and state that persists between frames, and it imports live model tensors read-only with no copy. It writes its own vertex, fragment and compute shaders in WGSL, with its own blending and depth, and it composes compute, render and post passes. The output draws into a panel with the camera given, and an ID buffer keeps picking. Caliper validates each program before it runs and holds it inside its budgets.

The original M5 induction-head demo left the product repository during product formalization. All programmable-graphics acceptance tests and instrument parity checks now run on the canonical MNIST example (`python/caliper/examples/mnist.py`).

## Graphics Consolidation

M6 supplies library pieces for points, lines, arrows, boxes, meshes, images, depth maps, segmentation masks, camera frustums, surfaces, and paths. The pieces use the same manifest and WGSL contract as an agent's own graphics. The scene view, points view, and Caliper Web draw through these pieces. Caliper Py keeps `caliper.scene` as the interface for a script that logs common shapes.

Piece resources accept `u8` and `u16` elements and typed textures. Large resource versions travel in parts, then each viewer assembles a complete version before it draws. The [piece reference](../agents/pieces.md#piece-sources) lists the capacities, and [Caliper Net 3.2](../reference/wire-protocol-3-2.md#resource-parts) defines the parts.

[Instrument ABI epoch 3](../development/compatibility-and-epochs.md#instrument-abi-epoch-and-service-revisions) removed the geometry and export services, and legacy demos and archived C++ instruments that depended on them left the repository. Instrument ABI epoch 4 later unified the C interface under Instrument ABI.

Library pieces now own every scene draw, and each sender uses the piece form for every scene batch. The change removes the built-in draw route and stage hooks. A read-only converter preserves old per-shape recordings. The Vulkan renderer stays for the Windows interface, and the graphics layer's Vulkan backend remains planned. Caliper Web draws programs, series labels and colors, controls, and layout from the same blueprint as the app. Viewer controls keep the origin restrictions.

The library tests check pixels and picks, and comparison tests for the app and Caliper Web cover each piece. All acceptance tests and the MNIST instrument comparison check the app and Caliper Web against the same recorded data. [Testing](../development/testing.md) describes the test suites.

## Circuit Tracing and Steering

M7 and M8 delivered live tensor publication and controls for TransformerLens, circuit-tracer, and SAELens. Dictionary adapters load sparse autoencoders and transcoders, and disk or live indexes resolve top 33-token feature examples. Circuit attribution runs circuit-tracer with published pruning thresholds and publishes graphs, examples, and paired probabilities to library pieces. Live interventions clamp, scale, add, ablate, and patch activations and update graphs, bars, examples, and continuations in live instruments. The Gemma 2 2B Circuit Trace demo moved into a standalone external repository, while the generic interpretability layer remained in Caliper.

## UI Piece Runtime

M9 delivered Phases 1 and 2 of Luau UI pieces in Caliper App and Caliper JS ([UI Pieces](../development/ui-pieces.md)). Each UI piece adds a `ui.luau` script that draws an immediate-mode panel over Dear ImGui, ImPlot, and a clipped 2-D canvas. The same script runs on Metal, Vulkan, and WebAssembly because both native core and `caliper-views.wasm` embed Luau `0.748`. Phase 1 ([#110](https://github.com/sternbild-org/caliper/pull/110), [#111](https://github.com/sternbild-org/caliper/pull/111), [#113](https://github.com/sternbild-org/caliper/pull/113)) shipped the architecture, strict type checker, sandbox budgets, `UiCheckpoint` stack recovery, and panel error card. The strict checker validates every script before load, and a memory cap stops runaway allocation without OS access.

Phase 2 ([#117](https://github.com/sternbild-org/caliper/pull/117), [#120](https://github.com/sternbild-org/caliper/pull/120), [#122](https://github.com/sternbild-org/caliper/pull/122), [#124](https://github.com/sternbild-org/caliper/pull/124), [#125](https://github.com/sternbild-org/caliper/pull/125), [#128](https://github.com/sternbild-org/caliper/pull/128)) completed the v1 `ui`, `plot`, `canvas`, and `theme` modules. Scripts read `state`, `params`, `sources`, and `picks`, and they send reviewed, undoable actions through `cmd`. Phase 2 also added `plot.heatmap`, interactive plot handles, canvas pointer input, and colormapped small-tensor images through `ui.image` and `canvas.image`. Builder schemas and Caliper MCP let agents author UI pieces directly, and foreign-piece review cards gate untrusted scripts in both viewers. A test fixture verifies the runtime across Caliper App, Caliper Web, and `caliper shot`. The earlier Phase 3 and Phase 4 items leave M9 and move to M15, M17, and the deferred list below.

## Packaged Install

M10 delivered a one-command install on Apple Silicon macOS ([Installation](../introduction/installation.md#packaged-install)). The install script verifies release checksums, places `Caliper.app` with an ad-hoc code signature, and links `caliper` on `PATH`. It also builds a private Python 3.12 environment for Caliper Py and Caliper AI with `uv`. Users add optional stacks (`torch`, `examples`, `interp`, and `notebook`) on demand through `caliper setup` or Settings (**⌘,** -> **Python Features**).

When Caliper App opens from Finder or the Dock, it loads the login-shell `PATH` and environment once at startup under a two-second hang guard. As a result, coding agents and custom commands on that `PATH` start normally. A release workflow creates draft Apple Silicon releases with checksums after clean-prefix acceptance checks pass, while Developer ID signing and notarization remain planned.

## Free-Form Drawing and Input

M12 delivered read-only model evaluation on custom inputs and a 2-D vector surface across Caliper App and Caliper Web. The `run.eval` command runs the watched model on inputs up to `16,384` finite numbers with zero review cards ([Read-Only Model Evaluation](../agents/run-control-and-events.md#read-only-model-evaluation)). Each completed call publishes `live:eval.*` outputs and per-layer activations, and single-slot replacement keeps rapid drags responsive. The 2-D vector surface on the GPU (`caliper_ui::VectorSurface`) renders its primitives over `ImDrawList` ([UI Pieces](../development/ui-pieces.md#implot-charts-and-2-d-vector-surface)). Scripts in `ui.luau` draw filled paths, Bezier curves, styled strokes, nested affine transforms, and hit-tested shapes on Metal, Vulkan, and WebGPU.

Fresh agents created the **Stroke Evidence** part (originally named Draw) in `examples/mnist/` from user questions alone ([MNIST](../examples/mnist.md#stroke-evidence)). **Stroke Evidence** (`examples/mnist/instruments/stroke_evidence/stroke_evidence.blueprint.toml`) lets a person sketch a `28x28` digit and inspect live layer activations and occlusion evidence. It lives in `examples/mnist/instruments/` with versioned pieces under `examples/mnist/pieces/` and verifies M12 end to end.

**Decision Boundary** (`examples/mnist/instruments/decision_boundary/decision_boundary.blueprint.toml`) verifies the same milestone. It blends two probe digits in linear, aligned, or sharp mode. It marks each class crossing with an interpolated estimate of `alpha`. [MNIST](../examples/mnist.md#decision-boundary)

## Later Milestones

M11 (Live Linked Views) delivered same-frame links from UI pieces to GPU views and the step cursor ([MNIST](../examples/mnist.md)). It made `clicked` a boolean on `CanvasInput` and `ImageInput`. It added a direct continuous channel for `state.set` and `cursor.*` to update GPU views and step history. It also added the `scene` module to place GPU views inside a UI piece panel in Caliper App and Caliper Web. A fresh agent built the Grand Tour of MNIST (`examples/mnist/instruments/class_separation/class_separation.blueprint.toml`) to verify live linked views end to end.

M13 (Caliper C++) delivered one CMake package (`Caliper`) with two components: `Caliper::Caliper` and `Caliper::Embed` ([Caliper C++](../cpp/index.md)). `Caliper::Caliper` sends tensors, series, and scenes over local shared memory and wire protocol v3 without a window. It also supplies run control, GPU programs through the producer runtime, and `caliper::watch` for LibTorch modules. `Caliper::Embed` shows live views inside a native window or offscreen through the C view library (`caliper-embed`). The C++ MNIST program (`examples/mnist/train.cpp`) verifies the package end to end with Caliper App, Caliper Web, and the unchanged Grand Tour instrument.

M14 (On-the-Spot Generation) delivered the [Instrument Design](../agents/instrument-design.md) method page, question-only agent briefs, `blueprint.check` offscreen self-checks, and static and rendered UI lint. It also added a `staged: true` display gate, bounded-heap Luau GC reclamation, and isolated fresh-agent trials on live MNIST runs. M15 (Custom Interface Layer) is in progress and unifies vector drawing across `canvas`, `plot`, and `scene`. It adds host gestures, linked hover and selection, `anim` motion, `ui.area` layout, furniture modules, and a host loading gate. It also adds `blueprint.check` gesture replay, a reference gallery, rebuilt exemplars, and format cleanup, and native chrome and C++ instruments stay intact. The Beta takes in the loading gate, which becomes the staged loading surface for every wait. The other parts of M15 stay in progress.

M16 (Stable Diffusion Demo) delivered Demo Manager and the Stable Diffusion 1.5 demo in Caliper App. Demo Manager lets users list, install, remove, and update built-in and external demos from Caliper CLI and Settings. The external [Stable Diffusion](../examples/stable-diffusion.md) example runs Stable Diffusion 1.5 live in Caliper App. It streams 18 U-Net activation slabs, clean-image x0 previews, and DAAM word maps across all 51 PNDM evaluations. Three Caliper App views show the U-Net in 3D, cross-attention word attribution, and a hosted LoRA fine-tune, and M23 restores the scheduled LoRA fork. The demo lives in its own repository and installs on demand through Demo Manager, like Circuit Trace.

M17 (Saved Instruments) adds saved and editable instruments and workspace pieces ([Saved Instruments](../builder/saved-instruments.md)). A person opens any built-in exemplar as a saved copy (`SPC-55`), and a bundled demo instrument stays an original that a save cannot overwrite. An orderly restart restores the open blueprint and undo history. After an application crash, the app restores the last complete checkpoint (`SPC-41`). The edits of one agent turn make one undo step if they fit within the history byte limit (`AGT-20`). On macOS, each native library instrument runs in its own host process. The app serves its data, metrics, artifact, feed and log services through proxies (`COR-22`). Blueprint instruments stay in the app process.

The `caliper_m17_demo_acceptance` script checks saved copies, agent turn history, and recovery after an orderly `SIGTERM` exit on a real MNIST run. It also checks quarantine and app response after `SIGKILL` ends the separate native MNIST instrument host. The Beta checks Class Separation, Stroke Evidence, and Spatial Robustness. Prior runs on the installed macOS app passed for all three instruments. M17 completes the full local app.

M27 (Responsive App, `COR-54`) keeps a runtime for each instrument in an open project. Caliper prepares instruments and creates pipelines in the background, and it keeps the pipelines in a cache. A scan job keeps the previous result visible until the new result is complete. The stage model shows progress during start-up, project open, run start, and model loads. A hosted run stays open in a finished state after its last step, so that its instruments still load, scrub and evaluate until the person stops it. M27 adds a latency record and documentation, and it ends when the founder accepts the installed MNIST and Stable Diffusion demos. M27 is in progress. The Beta takes in the scan jobs that keep the previous complete result and the staged loading surface for project open and run start. The kept programs of all instruments of a project and the finished state of a hosted run already exist. The other parts stay planned and follow the fault-causing part of M26.

The targets take their measured values from F1 (Load Measurement), which records load stages on live, paused, and ended MNIST runs. F1 shows which operations can meet the published response limits.

| Operation | Target | Source |
|---|---|---|
| Input acknowledgement | The next presented frame | Display refresh with `Fifo` presentation and Nielsen's 0.1 second limit |
| Frame during a load | At most 0.1 second per frame | Nielsen's 0.1 second limit |
| Switch to a kept instrument | A complete view within 0.1 second if F1 confirms it | Nielsen's 0.1 second limit and the F1 measurement |
| First open of a tab on a live run | Within 1 second if the measured minimum permits it | Nielsen's 1 second limit. The minimum includes the wait for a step boundary and the time to compile one program. |
| First project open and start-up | The F1 baseline with progress for all stages | The F1 measurement. Nielsen recommends a percent-done indicator for waits above 10 seconds. |
| Scrub and gestures | The PR #236 baseline for the same demo and machine | Measurement in PR #236 |

M18 (Time Axis) adds recordings and timelines for any logged data and model tensors, including saving and reopening a recording, several timelines, and scrubbing across all streams. Before Caliper designs its own format, this milestone evaluates whether to adopt or import an existing open recording format and data model.

M19 (Node Editor) is in the Beta. In Build mode, use the [Graph view](../builder/node-editor.md) to edit a blueprint and its connections.

M20 (Compiled WebAssembly Modules) lets instruments include compiled Rust, C, or C++ WebAssembly modules for irregular CPU-heavy work that neither Luau nor WGSL handles well, such as force-directed graph layout, live t-SNE or UMAP, clustering, nearest-neighbour search, and computational geometry. Each module runs sandboxed near native speed in Caliper App and Caliper Web through an established WebAssembly runtime rather than a custom one. Agents get a managed toolchain through `caliper setup` with cached builds and clear errors, removing the edit-loop bottleneck described in [UI Pieces](../development/ui-pieces.md#guest-webassembly-and-live-c). One exemplar proves the milestone: live layout of an attribution graph with thousands of nodes, or live UMAP on activations, reacting in the same frame as a drag. M20 settles `SPC-21` for first-party use only, and third-party modules wait for the ecosystem phase.

M30 (Browser Producer) lets a small model train in the web page itself. The page runs the training loop on WebGPU with an established library, ONNX Runtime Web training or TensorFlow.js, and sends the tensors of each step to the Caliper Web runtime in the same page. No Python process, server or Caliper App takes part, so a reader can try an instrument with no install. The milestone is for small models, such as the MNIST network. Instruments that need Python evaluation or interventions get browser versions or stay in Caliper App. A page without WebGPU shows a recorded run instead.

M24 (Image Sequences and Training Data) adds image grids, sequences, and augmentation preview. M25 (Library Completion) adds the other shapes as library pieces.

M33 (Multimodal Data) extends Caliper beyond images and tokens. Sound and voice come first. An instrument can play the audio of a step and show its waveform and spectrogram. It can also show the activations of a speech or voice model over time. Later parts add time series and sensor signals, video, point clouds and meshes, graphs, tables, and reinforcement-learning agents in their environments. Each part adds the data types, library pieces, and views that its mode needs. Each part also appears in a demo.

M22 (Browser Parity) brings M11 through M20 to Caliper Web with parity per component. M22 is in progress. The Beta takes in Caliper Web as a second window on the session of Caliper App on the same Mac, for the three hallmark instruments. The C++ runtime of the app, compiled to WebAssembly, draws each page, thus the browser and the app share one implementation. The app sends each frame to the page as one complete snapshot. The page needs WebGPU, and a browser without it shows a plate that names the supported browsers. Build mode and edits of saved instruments stay in the app for the Beta. A browser without the app, the other instruments and the other milestones in Caliper Web stay planned and follow the mechanical part of M26.

M34 (Cloud Streaming) will let people use the same interface on consumer devices for production models that run on commercial GPUs. It will use the offscreen views from M13, Caliper Web from M22 and the relay from M32 part two. M34 will follow completion of M22 because Data mode requires Caliper Web to draw every instrument.

Screen size will bound the total view data in each step, regardless of model size. Taps will run only for watched panels. Instrument programs on each GPU will reduce the data during training. If a model spans several GPUs, each GPU will reduce its own shard. Only the small results from the shards will merge.

A headless render node near the compute nodes will use the same C++ runtime to draw views offscreen. The browser will select a mode for each panel automatically. It will use measured bytes per step, frame time, device capability and available bandwidth.

| Mode | Panel Output |
|---|---|
| Data | The browser will draw the reduced tensors locally with WebGPU. |
| Pixels | The render node will draw the panel and stream video. The browser will select Pixels if the device lacks WebGPU or if local drawing costs more than data transfer. |
| Plain | HTML will show the status, session log and run controls. |

The target baseline for Data is a current browser with WebGPU. On a laptop or desktop, use current Chrome, Edge or Safari. On iPhone 11 or later, use iOS 26 or later. On Android 12 or later, use current Chrome. The device must support WebGPU. Older devices will use Pixels for instrument views.

The NVIDIA H100 and A100 lack a hardware video encoder. Pixels needs a GPU with an encoder, such as the NVIDIA L4 or L40S. Local and Spark sessions will keep the M32 message page when WebGPU is unavailable.

M29 (UI Pieces Off the UI Thread, `COR-56`) is complete. Part one gives each UI piece a private context and adds replay of complete frames. Part two runs live pieces on separate threads in Caliper App and adds **Stop** and **Restart**. Part two also removes the live UI piece frame time limit.

Part three runs live pieces in slices on the page's main thread in Caliper Web. It adds **Stop** and **Restart** to the browser. [#401](https://github.com/sternbild-org/caliper/pull/401) completes the milestone. If a script loops forever in a non-yieldable C callback, only the browser's unresponsive-page prompt can stop the page. See [Browser Stop and Restart](../development/ui-pieces.md#browser-stop-and-restart).

The founder approved M29 on 6 December 2026.

M28 (Browser Session Control, `COR-55`) is in progress. It will extend the browser window that a person opens from Caliper App with **Open in Browser**. The browser will show the shared instrument and send evaluation requests and run controls to the app session. The app and browser will use the same approval rules and show the same approval cards.

Session events and the instrument tabs will keep the app and browser in sync. The browser will keep the session after a reload. Static pages, such as the documentation embeds, have no session and send no commands. Run start, stop, and fork from either window belong to M23.

M32 (Remote Sessions) lets a person watch and steer a training run on another machine. The person uses Caliper App or Caliper Web on their own computer. The current local server listens on loopback and accepts connections only from local processes. M32 has two parts:

- Part one is in the Beta. It connects a Linux producer with CUDA to Caliper App or Caliper Web over an SSH tunnel. The connection passes the same guards as a local connection. The Beta demo uses an NVIDIA GB10 for the MNIST run and a Mac for both viewers.
- Part two will connect each viewer’s browser to the training run through a relay after the Beta. Viewers will sign in through the relay. The link will work without an SSH tunnel or a desktop app. A share link will still work when the person who shared it closes the laptop.

The run will send one data stream to the relay. The relay will forward the same data to each browser and return commands to the run.

When the page loads, Caliper Web will check for WebGPU. Each browser with WebGPU will draw the views with the WebAssembly runtime. The relay will not host an app for each link or render panels. Under M34, Cloud viewers alone can use video from an encoder on a separate render node.

If WebGPU is unavailable, a plain page will explain what is missing. It will list the supported browsers and offer **Open in Caliper App**. Caliper Web will not use a WebGL renderer. Local and Spark sessions will keep this page and will not use video from a server. The relay will count link opens that fail because WebGPU is unavailable. This count will help the team decide whether to change the design.

Each share link will have one role.

| Link Role | Permitted Actions |
|---|---|
| **Can view** (default) | Watch the live run, switch tabs, scrub through steps, zoom and inspect the data. |
| **Can control** | Use all **Can view** actions. Pause or stop the run and change run settings. |
| **Can build** | Use all **Can control** actions. Ask the agent in chat to build or change instruments, and approve agent actions. |
| **Owner** | Use all **Can build** actions. Change or revoke share links. |

**Can build** is above **Can control** because agent actions run new code on the training machine. A pause or a stop does not.

Each viewer’s tab, step, zoom and inspection choices will stay private. Run controls, settings, approvals and instrument changes will affect everyone. An instrument that a link holder builds or changes will appear for everyone in the session, and each viewer will still choose their own tab. If actions conflict, the last action will take effect. The session log will show each run action and instrument change, and who made it. Everyone in the session will see this log.

After M23 adds saved runs and M18 adds recordings, links will stay valid after a run ends. Viewers will be able to scrub through the recorded run.

An optional later change could show the status line and session log without WebGPU. This page would have no instrument views. Link holders with **Can control** could pause or stop the run on this page. Link holders with **Can build** could also approve agent actions there.

M23 (Training Debugger) follows M32 part two directly. It gives a person control over checkpoints and forks, and it takes the work that M4 did not deliver. M23 restores the `run.fork` command and the scheduled fork of `finetune-1` that creates `finetune-2` at step 100 in the Stable Diffusion demo. As a known limit, the Fine-Tune instrument of the external Stable Diffusion demo depends on the fork, and M23 restores that instrument. It binds the second run, and its "Fork at Step 800" button sends `run.fork`, which this version refuses. M23 has these parts:

- Checkpoint policies that the person chooses, such as every N steps, the last K, or the best K by a metric, with pins of the present moment. The app shows the disk cost before the person commits.
- A checkpoint that holds all the state that decides the next step, so that a fork that changes nothing repeats its parent.
- Restart, rewind, and fork from any recorded step, also of a run that ended. A rewind starts a new variant and overwrites nothing.
- A tree of all runs and their variants, with the progress of each, that survives a restart of the app.
- A parent and its fork side by side, live.
- The Runs panel with run start, stop, and fork, in Caliper App and in Caliper Web.
- The checkpoint browser (`RUN-10`), import of other trackers' logs (`RUN-12`), and hyperparameter sweep views (`RUN-13`), and training debugging as parts of the MNIST demo.

M26 (Code Cleanup) is a structural pass over the codebase, in two parts. Part one removes causes of faults and follows the Beta closely. Part two is mechanical and runs in one quiet period before browser work goes further. A measurement on 2026-12-03 found 23 product files with more than 2,000 lines. The largest are `src/host/ui_piece/ui_vm_graphics.cpp` (5,697 lines), `src/host/ui_piece/ui_vm.cpp` (3,920), `src/host/blueprint_runtime/blueprint_runtime.cpp` (3,842), `src/host/builder/agent_settings.cpp` (3,750), and `src/main.cpp` (3,046). Parallel work conflicts most often in these files. Part two splits them along the boundaries that they already have (`HYG-10`), and it completes the top-level layout cleanup (`HYG-05`).

Part one audits the check scripts and the test code. The test code has about 209,000 lines, beside about 381,000 lines of product code. The audit removes checks that only police the process and keeps tests in proportion to the code that they cover (`HYG-13`). Part one also gives the modules of Caliper App one direction of dependency and one source path for the app, the offscreen view, and the embedded view.

Part two also reduces the overlapping terms panel, view, piece, program, entity, and primitive to fewer concepts (`HYG-14`). The choice for Caliper Web is made: it uses the C++ runtime compiled to WebAssembly in place of its TypeScript blueprint renderer (`HYG-15`). The TypeScript renderer leaves the repository when the Beta ships the new page.

M31 (GPU Continuous Integration) adds the full GPU and [real-model gate](../development/testing.md#local-real-model-gate) to [CI](../development/ci.md). The local gate runs the full set until CI runs it. A self-hosted Apple-silicon runner runs the suites first. The DGX Spark then runs the CUDA suites.

Hosted macOS can run native Metal suites when the runner exposes a Metal device. The hosted Build workflow can skip CTest suites that need GPU support the runner lacks, such as PyTorch MPS. Its CTest summary emits a notice in the CI log and lists the skips and their reasons in the job summary.

Installable packages will extend Demo Manager when the ecosystem phase starts, with a catalog outside the app and an instrument entry type that installs pinned pieces without a Python environment.

### Scene Rendering

The roadmap includes two planned updates for the scene view. Multisample anti-aliasing (MSAA, `REN-29`) will smooth the edges of shapes. The native and WebGPU renderers will draw thick lines and ribbons with widths in pixels (`REN-30`).

## Built-In Demos

Caliper has two canonical demos. MNIST is built into Caliper App, and Stable Diffusion is an optional external example. Each user-facing feature appears once, in the demo whose model can show it. A milestone is done only when its feature appears in a demo. A demo for language models comes later, and M33 adds a demo for sound and voice.

| Demo | Model | Role |
|---|---|---|
| MNIST | The published PyTorch MNIST network, in `examples/mnist/` | The demo of the docs, built into Caliper App. Its PyTorch dependency installs on first open through the `examples` Python feature (`caliper setup examples`) |
| Stable Diffusion | Stable Diffusion 1.5 | The demo of the site hero, an optional external example in its own repository ([Stable Diffusion](../examples/stable-diffusion.md)). Users install it on demand through Demo Manager, and `registry/examples.toml` pins its published commit |

The table maps each feature to its place in a demo. A row with the status Gap marks a shipped feature that no demo shows yet.

| Feature | Demo | Part | Milestone | Status |
|---|---|---|---|---|
| Live linked views | MNIST | Class Separation | M11 | Done |
| Free-form drawing and model input | MNIST | Stroke Evidence and Decision Boundary | M12 | Done |
| Caliper C++ | MNIST | The same run from C++ | M13 | Done |
| Demo Manager | Stable Diffusion | Demo Manager | M16 | Done |
| The U-Net in 3D | Stable Diffusion | U-Net | M16 | Done |
| Cross-attention word attribution | Stable Diffusion | Word Attribution | M16 | Done |
| LoRA fine-tune (scheduled fork returns in M23) | Stable Diffusion | Fine-Tune | M16 | Done |
| Remote session | MNIST | Live view of the GB10 run over an SSH tunnel | M32 part one | Planned |
| Training debugging | MNIST | Training Debugger | M23 | Planned |
| Run control, hosted runs, GPU programs, library scene pieces, and UI pieces | MNIST | Not placed yet | M1 to M10 | Gap |
