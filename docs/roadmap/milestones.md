# Milestones

This page lists the milestones of Caliper's current trajectory, Agent-Built Playground, and the state of each one.

## Progress

| Milestone | Scope | Status | Pull Request |
|---|---|---|---|
| M0, Reconciled Base | Graphics layer, scenes, Caliper Wire Protocol 3.2, picking | Done | [#24](https://github.com/AhmedKhan-GH/caliper/pull/24) |
| M1, Agent-Built Instruments | Live scene panels, controls, run control, and events over Caliper MCP in blueprint-based instruments | Done | [#25](https://github.com/AhmedKhan-GH/caliper/pull/25) |
| M2, GPU Programs | Agent-written WGSL over live tensors, stages, sandbox, first ablation | Done | [#27](https://github.com/AhmedKhan-GH/caliper/pull/27) |
| M3, Instrument Building | Tensor-derived entities, operators, shared state, time cursor, annotations and all control kinds in blueprint-based instruments | Done | [#28](https://github.com/AhmedKhan-GH/caliper/pull/28) |
| M4, Hosted Runs | Start, fork, and stop a model run from Caliper App and over Caliper MCP | Done | [#26](https://github.com/AhmedKhan-GH/caliper/pull/26) |
| M5, Programmable Graphics | Pieces with a derive half in the run and a draw half in the viewer, written by the agent, in Caliper App and Caliper Web | Done | [#34](https://github.com/AhmedKhan-GH/caliper/pull/34) |
| M6, Graphics Consolidation | Library scene pieces, typed resources, dashboard parity, and removal of the built-in draw route | Done | [#42](https://github.com/AhmedKhan-GH/caliper/pull/42) |
| M7, Derivation Catalog | Model probes, SAELens and circuit-tracer dictionaries, example indexes, and attribution graphs as library pieces and commands | Done | [#45](https://github.com/AhmedKhan-GH/caliper/pull/45), [#51](https://github.com/AhmedKhan-GH/caliper/pull/51) |
| M8, Steering and Intervention | Feature steering, scaling, clamping, and activation patching on TransformerLens models | Done | [#51](https://github.com/AhmedKhan-GH/caliper/pull/51) |
| M9, Saved and Editable Instruments | Saved and editable blueprint-based instruments with UI pieces, workspace pieces, installable instruments as packages, and the node editor | In progress | [#110](https://github.com/AhmedKhan-GH/caliper/pull/110), [#111](https://github.com/AhmedKhan-GH/caliper/pull/111), [#113](https://github.com/AhmedKhan-GH/caliper/pull/113) |
| M10, Packaged Install | Disk-image and one-command install on Apple Silicon with First-Launch Setup, a draft release, and feature setup | Done | [#118](https://github.com/AhmedKhan-GH/caliper/pull/118), [#119](https://github.com/AhmedKhan-GH/caliper/pull/119), [#121](https://github.com/AhmedKhan-GH/caliper/pull/121), [#123](https://github.com/AhmedKhan-GH/caliper/pull/123), [#127](https://github.com/AhmedKhan-GH/caliper/pull/127) |
| M11, Browser Parity | The rest of an instrument in Caliper Web | Planned | |
| M12, Training Debugger | First acceptance demo | Planned | |
| M13, Image Sequences and Training Data | Image grids, sequences, augmentation preview | Planned | |
| M14, World-Model Playground | Second acceptance demo | Planned | |
| M15, Vector Drawing and Library Completion | 2-D vector drawing, and the remaining shapes as library pieces | Planned | |
| M16, Time Axis | Recordings and timelines | Deferred | |
| M17, Compiled WebAssembly Modules | Compiled WebAssembly modules for heavy computation | Deferred | |

## Order

The milestones up to M4 ran in the order M0, M1, M4, M2, M3. Hosted runs came before GPU programs, so that each later demo starts its own run. From M5 on, the numbers follow the order of work. Programmable graphics comes first, because the agent authors the graphics: it writes its own buffers, pipelines and passes, and the built-in primitives become a library on that layer. The derivation catalog follows as library programs, and steering and intervention can run beside it. M10, Packaged Install, follows M9, because packaging comes after the four priorities of [Direction](direction.md).

Each milestone ends in a state that works. A milestone is done when the release build is clean, the suites and the browser checks pass, a demo script runs without a person, the docs are written, and a short check shows the result.

## Agent-Built Instruments

M1 lets an agent build a live instrument on an active script through Caliper MCP alone. The script needs one line, `caliper.watch(model, optimizer)`. The agent adds a scene panel and controls, and a slider changes the learning rate at the next step after an approval card. A click in the scene returns to the agent as an event.

## Hosted Runs

M4 lets a person or an agent start a model run from Caliper App, with no custom script. A run can be forked at a checkpoint with a changed parameter, and the two runs show side by side. A review card states exactly what runs before it starts.

## GPU Programs

M2 lets an agent write WGSL programs that read live training tensors on the training GPU with no copy. A program writes geometry for a scene entity or pixels for a panel. A sandbox keeps model tensors read-only, stops a program at its time limit and holds it inside a memory budget. Programs run every N steps, so training keeps its speed. The first intervention, an ablation of a module output through a toggle, came in the same milestone.

## Instrument Building

M3 lets an agent turn any tensor of the running model into a visual with no scene code in the script. The `surface` and `path` operators derive geometry on the GPU. Shared state connects the views: a pick in one panel changes another, and a time transport moves one cursor through the recent steps. Annotations, bound text readouts, segmented groups and every control kind complete the interface.

## Programmable Graphics

M5 gives the agent the graphics layer itself, inside the sandbox. The agent declares buffers, textures and state that persists between frames, and it imports live model tensors read-only with no copy. It writes its own vertex, fragment and compute shaders in WGSL, with its own blending and depth, and it composes compute, render and post passes. The output draws into a panel with the camera given, and an ID buffer keeps picking. Caliper validates each program before it runs and holds it inside its budgets.

The original M5 induction-head demo left the product repository during product formalization. All programmable-graphics acceptance tests and dashboard parity checks now run on the canonical MNIST example (`python/caliper/examples/mnist.py`).

## Graphics Consolidation

M6 supplies library pieces for points, lines, arrows, boxes, meshes, images, depth maps, segmentation masks, camera frustums, surfaces, and paths. The pieces use the same manifest and WGSL contract as an agent's own graphics. The scene view, points view, and Caliper Web draw through these pieces. Caliper Python keeps `caliper.scene` as the interface for a script that logs common shapes.

Piece resources accept `u8` and `u16` elements and typed textures. Large resource versions travel in parts, then each viewer assembles a complete version before it draws. The [piece reference](../agents/pieces.md#piece-sources) lists the capacities, and [Caliper Wire Protocol 3.2](../reference/wire-protocol-3-2.md#resource-parts) defines the parts.

[Instrument ABI epoch 3](../development/compatibility-and-epochs.md#instrument-abi-epoch-and-service-revisions) removed the geometry and export services, and legacy demos and archived C++ instruments that depended on them left the repository. Instrument ABI epoch 4 later unified the C interface under Instrument ABI.

Library pieces now own every scene draw, and each sender uses the piece form for every scene batch. The change removes the built-in draw route and stage hooks. A read-only converter preserves old per-shape recordings. The Vulkan renderer stays for the Windows interface, and the graphics layer's Vulkan backend remains planned. Caliper Web draws programs, series labels and colors, controls, and layout from the same blueprint as the app. Viewer controls keep the origin restrictions.

The library tests check pixels and picks, and comparison tests for the app and Caliper Web cover each piece. All acceptance tests and the MNIST dashboard comparison check the app and Caliper Web against the same recorded data. [Testing](../development/testing.md) describes the test suites.

## Circuit Tracing and Steering

M7 and M8 delivered live tensor publication and controls for TransformerLens, circuit-tracer, and SAELens. Dictionary adapters load sparse autoencoders and transcoders, and disk or live indexes resolve top 33-token feature examples. Circuit attribution runs circuit-tracer with published pruning thresholds and publishes graphs, examples, and paired probabilities to library pieces. Live interventions clamp, scale, add, ablate, and patch activations and update graphs, bars, examples, and continuations in live instruments. The Gemma 2 2B Circuit Trace demo moved into a standalone external repository, while the generic interpretability layer remained in Caliper.

## Packaged Install

M10 delivered a one-command install on Apple Silicon macOS ([Installation](../introduction/installation.md#packaged-install)). The install script verifies release checksums, places `Caliper.app` with an ad-hoc code signature, and links `caliper` on `PATH`. It also builds a private Python 3.12 environment for Caliper Python and Caliper Agent with `uv`. Users add optional stacks (`torch`, `examples`, `interp`, and `notebook`) on demand through `caliper setup` or Settings (**⌘,** -> **Python Features**).

When Caliper App opens from Finder or the Dock, it loads the login-shell `PATH` and environment once at startup under a two-second hang guard. As a result, coding agents and custom commands on that `PATH` start normally. A release workflow creates draft Apple Silicon releases with checksums after clean-prefix acceptance checks pass, while Developer ID signing and notarization remain planned.

## Later Milestones

M9 delivers UI pieces, saved and editable blueprint-based instruments, workspace pieces, installable packages, and the node editor. A UI piece is a sandboxed Luau script that draws a panel interface each frame through an immediate-mode ImGui and ImPlot API. The same script runs in Caliper App and Caliper Web because the Luau VM ships in native core and WebAssembly. Each script reads blueprint state, sources, picks, and linked selections, and it acts through the command table with review and undo. Type checks run before load, per-frame step and memory caps apply without OS access, and faults show a panel error card.

M9 runs in four sequential phases:

1. **Phase 1 (Runtime Foundation):** Done in [#110](https://github.com/AhmedKhan-GH/caliper/pull/110), [#111](https://github.com/AhmedKhan-GH/caliper/pull/111), and [#113](https://github.com/AhmedKhan-GH/caliper/pull/113). It embeds Luau `0.748` with strict type checks, sandbox budgets, `UiCheckpoint` recovery, and browser parity.
2. **Phase 2 (Full Interface and Builder Integration):** In progress. It completes the v1 layout, widget, ImPlot, `canvas`, `theme`, `sources`, `picks`, and `cmd` bindings and integrates Builder commands and Caliper MCP.
3. **Phase 3 (Library UI Pieces and Built-In Removal):** Library UI pieces re-express all eight panel primitives and nine control kinds. After each piece reaches parity in Caliper App and Caliper Web, Caliper deletes its hard-coded C++ version, as M6 removed the built-in draw route. Native app chrome (landing screen, docking, and panes), C++ instruments, and saved blueprints stay intact.
4. **Phase 4 (Packages and Node Editor):** Caliper adds saved and editable instruments, workspace pieces, and installable instrument packages, then builds the node editor last.

M11 completes Caliper Web parity beyond the dashboard viewer. M12 to M15 cover the two acceptance demos, image data, and vector drawing. M16 defers recordings and timelines. M17 defers compiled WebAssembly modules for heavy logic after M9 settles agent-written UI with Luau UI pieces.
