# Module Map

This page maps every source directory, native build target, Python module, Caliper JS bundle, and Rust crate across the repository. Contributors can trace any subsystem from its source folder to its CMake, Python, Node, or Cargo target.

## Caliper App and Public Interfaces

The native C++ and Objective-C++ tree for Caliper App starts at `src/main.cpp`, `src/app_paths.cpp`, and `src/host/`. Public C headers for the Caliper C++ view part sit in `include/caliper/` (`embed.h`, `live.h`, `live_views.h`, `live_net.h`). Caliper SDK headers, CMake rules, and test fixtures sit in `sdk/` (`sdk/include/caliper/`, `sdk/cmake/`, `sdk/testing/`). Root files in `src/host/` implement core services: instrument manifests, negotiation, crash guards, Caliper CLI dispatch, `JobSystem`, `tensor_bridge.cpp`, and DuckDB stores (`metrics_store.cpp`, `feed_store.cpp`, `artifact_store.cpp`, `data_store.cpp`). Platform files at the root of `src/host/` handle Metal and CUDA device queries (`device_query_apple.mm`, `device_query_cuda.cpp`) plus OS sensors (`feed_provider_mac.mm`, `feed_provider_win.cpp`).

Four graphics directories divide GPU responsibilities into clean layers. `src/host/gfx/` provides `caliper_gfx::Backend`, validation, handle tables, uniform arenas, `metal_backend.mm`, `recording_backend.cpp`, and generated WGSL shader tables. `src/host/renderer/` implements `HostRenderer` for Metal (`metal_renderer.mm`), Vulkan (`vulkan_renderer.cpp`, `cuda_driver.cpp`), and browser WebGPU (`webgpu_renderer.cpp`, `webgpu_backend.cpp`). `src/host/scene/` owns `SceneTree`, orbit and pinhole cameras, `label_layout.cpp`, picking, paths, and scale bars in `caliper_scene`. `src/host/draw/` connects scene batches and WGSL pieces to `caliper_gfx` through `DrawRuntime`, `DrawHost`, `ScenePieces`, and `library_pieces.cpp`.

Large host translation units split along clear functional seams so builds stay modular and fast. In `src/host/net/`, the hub separates lifecycle (`hub.cpp`), per-viewer flow control (`hub_flow.cpp`), producer sessions (`hub_producer.cpp`), scene bundles (`hub_scene.cpp`), and viewer subscriptions (`hub_viewer.cpp`). In the same directory, the Caliper Net wire-protocol codec separates core frames (`wire.cpp`), controls and interpretation (`wire_controls.cpp`), GPU programs and resources (`wire_programs.cpp`), scenes (`wire_scene.cpp`), and timelines (`wire_timelines.cpp`). In `src/host/builder/`, the side chat splits its state machine (`side_chat.cpp`), agent discovery (`side_chat_agents.cpp`), its view (`chat_view.cpp`), and rectangle layout (`side_chat_layout.cpp`). The view holds the ImGui draw routines and links no agent code: it reads the conversation as data and changes it through an actions interface. In `src/host/live/`, typed live views split C entry points (`live_views.cpp`), ImGui windows (`live_views_draw.cpp`), Apple Metal buffer queries (`live_views_metal.mm`), and scene panels (`live_views_scene.cpp`). In the same folder, `live_session.cpp` and `live_client.cpp` implement the portable POSIX core (`caliper_live_posix`) for shared-memory sessions on macOS and Linux.

`src/host/runner/` implements managed child processes and viewer links in `caliper_runner`. Its files are `model_runner.cpp`, `run_connection.cpp`, `child_process_posix.cpp`, and `child_process_win.cpp`. On macOS, `src/host/instrument_process/` builds `caliper-instrument-host` and `caliper_process_services` for out-of-process library instruments, `IOSurface` frames, and store proxies over Arrow IPC. Other host subdirectories supply Caliper API routes (`src/host/api/`), offscreen screenshots (`src/host/app/`), host catalog adapters (`src/host/catalog_providers/`), and the Caliper C++ view part wrappers (`src/host/embed/`). Top-level pages live in `src/host/pages/`, headless GPU derive passes live in `src/host/producer/`, native blueprint rendering lives in `src/host/blueprint_runtime/`, and Sternbild UI assets live in `src/host/ui/`.

| Folder | CMake Targets | Role |
|---|---|---|
| `src/host/api/` | `caliper_api`, `caliper_api_session` | Caliper API (`/v0`), tokens, `CommandGateway` |
| `src/host/app/` | `caliper` | Offscreen capture driver (`shot.cpp`) |
| `src/host/builder/` | `caliper_builder_pane`, `caliper_side_chat`, `caliper_widget_surface`, `caliper_agent_settings`, `caliper_runs_panel` | `AppSession`, `BlueprintPage`, `BuilderPane`, `SideChat`, approvals |
| `src/host/catalog_providers/` | `caliper_catalog_providers` | Live view, OS feed, and `MetricsCatalog` adapters |
| `src/host/draw/` | `caliper_draw`, `caliper_draw_host` | `DrawRuntime`, `DrawHost`, `ScenePieces`, `library_pieces.cpp` |
| `src/host/embed/` | `libcaliper`, `caliper_embed` | The Caliper C++ view part C interface (`embed_core.cpp`, `embed_views.cpp`) |
| `src/host/gfx/` | `caliper_gfx` | GPU core, `metal_backend.mm`, colormaps, shaders |
| `src/host/instrument_process/` | `caliper-instrument-host`, `caliper_process_services` | macOS out-of-process library instrument host (`child.mm`, `session.mm`, `shared_surface.mm`, service proxies) |
| `src/host/live/` | `caliper_live_posix`, `libcaliper`, `caliper-viewer` | Portable POSIX core (`live_session.cpp`, `live_client.cpp`), `ShmSource`, `NetSource`, `SceneView`, `live_views_*.cpp` (Caliper Viewer) |
| `src/host/net/` | `caliper_net` | WebSocket server/client, `wire_*.cpp`, `hub_*.cpp` |
| `src/host/pages/` | `caliper` | Landing screen and instrument page |
| `src/host/producer/` | `caliper_producer` | Windowless GPU runtime for Python derive passes |
| `src/host/renderer/` | `caliper_metal_backend`, `caliper_vulkan_backend`, `caliper_view_layer` | Metal, Vulkan, CUDA driver, WebGPU renderers |
| `src/host/runner/` | `caliper_runner` | `ModelRunner`, `RunConnection`, POSIX/Win32 child processes |
| `src/host/scene/` | `caliper_scene` | `SceneTree`, cameras, `label_layout.cpp`, picking |
| `src/host/blueprint_runtime/` | `caliper_blueprint_runtime`, `caliper-blueprint-shot` | Native ImGui and ImPlot instrument runtime |
| `src/host/ui/` | `caliper_sternbild_ui` | Sternbild theme tokens, fonts, dock layout |

## Headless Builder Modules

The headless builder tree in `src/builder/` contains 11 independent C++ and Python modules added in sequence by `src/builder/CMakeLists.txt`. Every public header lives under `src/builder/include/caliper_builder/<module>/` beside `src/builder/include/caliper_builder/error.h`. Private implementation files and module tests stay inside `src/builder/<module>/`. None of these modules include or link `src/host/`.

Inside `src/builder/session/`, the core `Session` class splits across five translation units. `session.cpp` handles lifecycle and journal replay, `session_catalog.cpp` handles catalog and loader commands, and `session_blueprint.cpp` handles open-blueprint and `panel.data` commands. `session_preview.cpp` handles review and stacked previews, while `session_permissions.cpp` handles approvals and policy files. Dedicated handler files cover interventions (`intervene_commands.cpp`), run controls (`run_commands.cpp`), hosted runs (`runner_commands.cpp`), and browser blueprint reads (`panel_data_viewer.cpp`). Additional handler files cover pieces (`piece_commands.cpp`), GPU programs (`program_commands.cpp`), resources (`resource_commands.cpp`), annotations, cameras, cursors, entities, selection, and state.

The command layer in `src/builder/commands/command_table.cpp` defines all 97 typed commands and generates `src/builder/commands/command_table.json` through `caliper-builder-command-table`. [Caliper MCP Commands](../reference/mcp-commands.md) documents every agent-visible command derived from that table.

The programmable graphics library in `src/builder/programs/library/` holds four shared WGSL library modules and 15 built-in library pieces. The shared modules in `src/builder/programs/library/lib/` are `camera`, `colormap`, `easing`, and `pick` (`1.wgsl` each). The 15 version-1 library pieces in `src/builder/programs/library/pieces/` are `arrows`, `attribution_graph`, `boxes`, `depth`, `frustum`, `heat_grid`, `image`, `lines`, `logit_bars`, `mesh`, `path`, `points`, `segmentation`, `surface`, and `token_strip`. `src/builder/programs/programs_text.cmake` embeds all library modules and pieces directly into both the native app and the WebAssembly build.

| Module | Public Headers | Targets | Role |
|---|---|---|---|
| `src/builder/blueprint/` | `src/builder/include/caliper_builder/blueprint/` | `caliper_builder_blueprint` | Blueprint v3 TOML/JSON codecs, schemas, validators |
| `src/builder/programs/` | `src/builder/include/caliper_builder/programs/` | `caliper_builder_programs` | WGSL sandbox, reflection, 4 library modules, 15 pieces |
| `src/builder/text/` | `src/builder/include/caliper_builder/text/` | `caliper_builder_text` | Bound text templates (`bound_text.cpp`) |
| `src/builder/operators/` | `src/builder/include/caliper_builder/operators/` | `caliper_builder_operators` | Built-in WGSL compute operators (`path.wgsl`, `surface.wgsl`) |
| `src/builder/catalog/` | `src/builder/include/caliper_builder/catalog/` | `caliper_builder_catalog` | Source catalog entries, memory providers, tensor samples |
| `src/builder/commands/` | `src/builder/include/caliper_builder/commands/` | `caliper_builder_commands`, `caliper-builder-command-table` | Registry, schema checks, 97 commands, history, queue |
| `src/builder/loaders/` | `src/builder/include/caliper_builder/loaders/` | `caliper_builder_loaders` | DuckDB tabular, native tensor/media, Python subprocess loaders |
| `src/builder/acp/` | `src/builder/include/caliper_builder/acp/` | `caliper_builder_acp`, `caliper-acp-harness` | ACP v1 `AcpClient`, JSON-RPC, subprocess wrapper |
| `src/builder/session/` | `src/builder/include/caliper_builder/session/` | `caliper_builder_session`, `caliper_builder_session_host`, `caliper-builder-host` | Workspace `Session`, resolver, event ring, command handlers |
| `src/builder/mcp/` | `src/builder/include/caliper_builder/mcp/` | `caliper_builder_mcp`, `caliper-mcp` | Caliper MCP stdio bridge to `/v0/commands` |
| `src/builder/agent/` | `src/builder/include/caliper_builder/agent/` | `caliper_builder_agent`, `caliper-agent-conformance` | OS key store, conformance runner, Caliper AI (`python/caliper/agent/`) |

## Caliper Py, Interpretability, and Tools

Caliper Py lives in `python/caliper/` and builds four native nanobind extensions from `python/src/` beside `python/src/dlpack.h`. `python/CMakeLists.txt` builds `_native.mm` for embed views and `_live.mm` for shared-memory sessions. The same file builds `_producer.mm` for windowless `caliper_producer` compute and `_netio.cpp` for GIL-free wire output over `caliper_net`. `python/netio/CMakeLists.txt` also builds `_netio.cpp` standalone through `scripts/build_netio.py` so contributors test Python streaming without a DuckDB build.

Core Python modules in `python/caliper/` split protocol and runtime logic into focused files beside `__init__.py`, `live.py`, and `loader_host.py`. The wire codec splits across `_wire.py`, `_wire_frame.py`, `_wire_messages.py`, `_wire_controls.py`, `_wire_dataview.py`, `_wire_programs.py`, `_wire_recordings.py`, and `_wire_scenes.py`. Controls and interventions split across `_controls.py`, `_controls_blueprint.py`, `_controls_interventions.py`, `_controls_selection.py`, `_intervention_protocol.py`, `_interpret_protocol.py`, and `_ablate.py`. GPU program management splits across `_programs.py`, `_programs_types.py`, `_programs_cadence.py`, `_programs_outputs.py`, `_programs_pieces.py`, and `_programs_step.py`. Model hooks and managed runs live in `_watch.py`, `_watch_run.py`, `_managed.py`, and `_adapter.py`. Network and local routes split across `_net.py`, `_net_native.py`, `_net_ring.py`, `_net_controls.py`, `_net_dataview.py`, `_net_programs.py`, `_net_scene.py`, `_ring.py`, `_dataview.py`, `_scene.py`, `_scene_pieces.py`, `_inproc.py`, `_widget.py`, `_assets.py`, `_colors_gen.py`, and `_convert.py`.

The mechanistic interpretability package in `python/caliper/interp/` comprises `__init__.py` and 20 private modules. `_backend.py` wraps TransformerLens, `circuit-tracer`, and `sae-lens`, while `_graph.py` builds attribution graphs and publishes device tensors. `_index.py` serves disk and live feature example indexes, `_sweep.py` runs batched `hook_resid_pre` patch recovery, and `_validate.py` verifies direct effects through ablations. `_output.py` computes baseline versus steered probabilities and greedy continuations, while `_prompt.py` enforces bounded tokenization. `_publish.py` manages named device tensors and watch leases, while `_labels.py` and `_feature_labels.py` pack UTF-8 piece labels. `_memory.py` enforces machine-derived memory budgets and OS memory-pressure reactions, and `_admission.py` validates local checkpoints.

Hosted interpretability RPC and interactive inference runs live in the final eight modules of `python/caliper/interp/`. `_service.py` owns the step-boundary `InterpretationService` queue. `_entry.py` serves as the native managed-run entry point into `_hosted.py` (`HostedInference`). Three helper modules handle resources (`_hosted_resources.py`), RPC dispatch (`_hosted_service.py`), and selection or slider clamps (`_hosted_controls.py`). Two final helpers handle circuit presets (`_hosted_presets.py`) and progress status parameters (`_hosted_progress.py`).

Utilities and Rust shader crates live under `tools/`. `tools/interp/` holds three scripts: `build_index.py` for offline feature example indexes, `stop_records.py` for dictionary stop records, and `text_stream.py` for deterministic FineWeb-Edu partitions. `tools/shaders/` holds `generate.py`, `test_generate.py`, `validate_spirv.py`, and two Rust crates. `tools/shaders/caliper-wgsl/` builds the static `caliper_wgsl` runtime WGSL-to-MSL/SPIR-V compiler library. `tools/shaders/naga-driver/` builds `caliper-naga-driver` to translate built-in shaders in `src/host/gfx/shaders/` into committed C++ headers.

| Area | Key Files | Role |
|---|---|---|
| Native extensions | `python/src/_native.mm`, `_live.mm`, `_netio.cpp`, `_producer.mm` | Embed views, shared memory, GIL-free wire, Metal producer |
| Caliper Py | `python/caliper/_wire*.py`, `_controls*.py`, `_programs*.py`, `_watch*.py`, `_net*.py` | the Caliper Net wire protocol (version 3.2) codec, controls, GPU programs, hooks, streaming |
| Interpretability | `python/caliper/interp/_backend.py`, `_graph.py`, `_index.py`, `_sweep.py`, `_validate.py`, `_output.py`, `_service.py`, `_hosted*.py`, `_memory.py`, `_admission.py` | TransformerLens backend, traces, indexes, patching, hosted runs |
| Interp scripts | `tools/interp/build_index.py`, `stop_records.py`, `text_stream.py` | Offline index builder, stop records, token streams |
| Rust crates | `tools/shaders/caliper-wgsl/`, `tools/shaders/naga-driver/` | Runtime WGSL compiler library and build-time shader driver |

## Caliper JS and WebAssembly Targets

Caliper JS in `web/` compiles TypeScript sources with `esbuild` (`web/build.mjs`) into five distributable bundles. `scripts/build_web.py` copies all five bundles into `python/caliper/_web/`, where both the Python server and the native executable read them. `caliper-view.js` exports `<caliper-view>` and `<caliper-controls>`, while `caliper-widget.js` and `caliper-controls-widget.js` provide Jupyter anywidgets. `index.html` packages the standalone browser page with inlined fonts and script. `blueprint.html` packages the `/v0/blueprint` instrument page that the native `caliper` executable embeds at build time.

Source folders under `web/src/` mirror the native protocol and blueprint runtime boundaries beside top-level entries (`index.ts`, `element.ts`, `controls.ts`, `widget.ts`, `controls-widget.ts`, `wasm.ts`). `web/src/protocol/` splits wire protocol (version 3.2) support across `codec.ts`, `frame.ts`, `messages.ts`, `controls.ts`, `scenes.ts`, `programs.ts`, `timelines.ts`, and `param-text.ts`. `web/src/render/` holds `palette.gen.ts` (generated from Sternbild v2 tokens `design-v2.1.0`), `colormaps.gen.ts` (all 16 colormaps), `colormap.ts`, and `heatmap-2d.ts`.

| Folder | Key Files | Role |
|---|---|---|
| `web/src/client/` | `socket.ts`, `stream.ts` | WebSocket client, reconnects, subscriptions |
| `web/src/controls/` | `run.ts` | Run bar, parameter inputs, actions, text parameters |
| `web/src/mock/` | `mock.ts`, `static.ts`, `tensor.ts` | Deterministic mock streams for tests |
| `web/src/page/` | `index.html`, `main.ts`, `viewer.ts`, `caliper-view.d.ts` | Standalone browser page shell |
| `web/src/protocol/` | `codec.ts`, `frame.ts`, `messages.ts`, `controls.ts`, `scenes.ts`, `programs.ts`, `timelines.ts`, `param-text.ts` | TypeScript wire protocol (version 3.2) codec and UTF-8 text parameters |
| `web/src/render/` | `palette.gen.ts`, `colormaps.gen.ts`, `colormap.ts`, `heatmap-2d.ts` | Generated v2 tokens, 16 colormaps, Canvas 2D heatmap |
| `web/src/blueprint/` | `index.html`, `main.ts`, `page.ts`, `layout.ts`, `prepare.ts`, `draw.ts`, `plot.ts`, `controls.ts`, `programs.ts`, `types.ts`, `format.ts`, `look.ts` | Browser blueprint runtime over `/v0/blueprint` |
| `web/src/views/` | `base.ts`, `box3d.ts`, `camera.ts`, `heatmap.ts`, `histogram.ts`, `info.ts`, `interact.ts`, `picker.ts`, `plot.ts`, `points.ts`, `series.ts`, `theme.ts` | Canvas 2D fallback views, 3D camera, pickers |

The WebAssembly build in `web/wasm/CMakeLists.txt` is an independent Emscripten CMake project pinned by `web/wasm/emscripten-version.txt`. It builds three static libraries (`caliper_view_layer`, `caliper_blueprint_reader`, and `caliper_wire`) and links them into the `caliper-views` executable with `--use-port=emdawnwebgpu`. `caliper_view_layer` compiles the shared live views, scene core, `DrawRuntime`, `ScenePieces`, `library_pieces.cpp`, `webgpu_renderer.cpp`, `webgpu_backend.cpp`, ImGui, and ImPlot. `caliper_blueprint_reader` compiles the subset of `src/builder/blueprint/` needed to read `piece.toml` manifests, and `caliper_wire` compiles `src/host/net/wire*.cpp`. `scripts/build_wasm.py` compiles `web/wasm/` and stages `caliper-views-loader.js`, `caliper-views.js`, and `caliper-views.wasm` into `python/caliper/_web/` (while `scripts/fetch_wasm.py` downloads those outputs from CI artifacts).
