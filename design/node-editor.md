# Node Editor

This proposal specifies Milestone M19, a node graph editor in Caliper App for Version 4 blueprints (`caliper_blueprint = 4`). It complements the Builder Canvas (`docs/builder/builder-pane.md`) and Side Chat (`docs/agents/side-chat.md`) and edits the same open blueprint. The feature stays off by default so Beta behavior does not change.

## Purpose and Production Reference

A person views an instrument as a graph and edits sources, transforms, GPU programs, pieces, states, controls, and panels in place. The editor reads `OpenBlueprint` from `caliper_builder::Session` and sends every change through `BuilderPort`. As a result, graph edits, canvas gestures, blueprint text edits, and agent calls share one document. The editor never reads or edits runtime internals in `blueprint_runtime.*`, `ui_imgui.cpp`, or `blueprint_page.cpp`.

Established production tools set every visual and interaction rule:

- **Blender Shader and Geometry Nodes**: Left-to-right flow, left input pins, right output pins, Bezier wires, box select, canvas pan, and minimap.
- **Unreal Engine Blueprints**: Node focus syncs to the Properties column, invalid wires show validator reasons, and each drag forms one undo step.
- **TouchDesigner**: Live nodes show element type, shape, rate in Hz, active step, and error badges while a run streams data.

## Node Library and Build Integration

Caliper adopts an MIT-licensed Dear ImGui node library rather than a custom renderer. The candidates are `imnodes` (`Nelarius/imnodes`) and `imgui-node-editor` (`thedmd/imgui-node-editor`). Both must fit Dear ImGui `1.92.9 WIP` (`IMGUI_VERSION_NUM 19284`), 16-bit `ImDrawIdx` (`kBatchVerticesMax < 65536` in `src/host/ui_piece/ui_vector.cpp`), PR `#305` `thread_local GImGui` (`cmake/wrappers/imgui/caliper_imgui_config.h`), `-Wall -Wextra`, and ASan/UBSan/TSan (`tools/sanitize.sh`). They must also expose exact screen rectangles for `BlueprintOffscreen`, `caliper-builder-shot`, and `BlueprintUiDriver`.

### Library Comparison

| Criterion | `Nelarius/imnodes` (MIT) | `thedmd/imgui-node-editor` (MIT) |
|---|---|---|
| Footprint | 3 files (`imnodes.{h,cpp}`, `imnodes_internal.h`), ~2,300 lines | 13 files (`imgui_canvas.*`, `crude_json.*`), ~9,500 lines |
| ImGui `1.92.9 WIP` | Stable `ImDrawList` and `BeginGroup`, no operator clash | Hooks `ImGuiWindow::DC`, `_FringeScale`, operator clash |
| 16-Bit `ImDrawIdx` | Standard draw calls, no vertex rewrite | Rewrites `VtxBuffer` on zoom, extra channels |
| `#305` `GImGui` | One-line `thread_local GImNodes` plus per-pane context | Needs `thread_local s_Editor` plus `GImGui` audit |
| Sanitizers | Clean under `-Wall -Wextra`, ASan, UBSan, TSan | Extra warnings and redundant JSON parser |
| Screen Rects | Direct pixels (`GetNodeScreenSpacePos`, `GetNodeDimensions`, `GetItemRectMin/Max`) | Needs `CanvasToScreen` and zoom hit math |
| Navigation | Pan, built-in `MiniMap()`, node focus, no zoom | Smooth zoom, pan, `NavigateToContent` |

Caliper selects **`Nelarius/imnodes` (MIT)** because its small footprint avoids Dear ImGui `1.92.9 WIP` internal churn and operator clashes. It also exposes exact 1:1 screen rectangles for offscreen tests. Its one trade-off is no native zoom. Blueprint limits cap instruments at 64 sources, 64 panels, 64 controls, 64 states, and 16 programs (`src/builder/include/caliper_builder/blueprint/blueprint.h`). Thus pan, `MiniMap()`, and node focus navigate large graphs such as `spatial_robustness`.

### Vendored Source and CMake Target

Tracked files live in `third_party/imnodes/` (`imnodes.h`, `imnodes_internal.h`, `imnodes.cpp`, `LICENSE.md`, `README.md` with the pinned commit and `thread_local GImNodes` note). This mirrors `third_party/stb/`. The script `init-submodules.sh` restores tracked files under `third_party/` from `HEAD`, thus CI builds with no `.gitmodules` change. The file `third_party/imnodes/LICENSE.md` satisfies `NOTICE`, and PR 3 adds `imnodes` to `README.md` after PR `#408` and PR `#412` merge.

The file `src/host/builder/builder_pane.cmake` compiles `third_party/imnodes/imnodes.cpp` into a private static target `caliper_imnodes` (`CXX_STANDARD 17`). That target sets `IMGUI_DEFINE_MATH_OPERATORS` as `PRIVATE` so it never leaks into `imgui` or `caliper::ui_stack`. Because `caliper_imnodes` links `PUBLIC imgui`, it inherits PR `#305` `CALIPER_UI_STACK_DEFINITIONS` (`IMGUI_USER_CONFIG`) and 16-bit `ImDrawIdx`. The target `caliper_builder_pane` compiles `node_editor_*.cpp` under `-Wall -Wextra` and links `PRIVATE caliper_imnodes`. Neither `CMakeLists.txt`, `cmake/Dependencies.cmake`, nor `caliper::ui_stack` changes.

Each `BuilderPane::Draw` owns one `ImNodesContext*` and one `ImNodesEditorContext*`. Inside `draw_graph()`, a frame-thread RAII guard binds both contexts and calls `ImNodes::SetImGuiContext(ImGui::GetCurrentContext())`. On exit, it resets `GImNodes` to `nullptr`. Zero globals cross threads, and no `ImGuiContext*` stays cached across frames.

## Feature Gate and Access

The Node Editor stays off by default via `CALIPER_NODE_EDITOR` (bool, default `0`). When unset or `0`, `BuilderPane` runs its unchanged Canvas path and shortcuts, and `test_builder_shot` (40 commands, 6 PNGs) stays pixel-identical. The entry `[entries.CALIPER_NODE_EDITOR]` goes in `registry/env.toml` right after `CALIPER_DEMO_CATALOG`, disjoint from PR `#381` through PR `#386`. The command `python3 scripts/registry.py --write env` updates `src/host/env_gen.h` (`caliper_env::kNodeEditor`), `python/caliper/_env_gen.py`, `web/src/env.gen.ts`, and `docs/reference/folders-and-environment.md`. For tests, `BuilderPane::Options` also accepts `std::optional<bool> node_editor`.

To open the Node Editor in Caliper App:

1. Start Caliper App with `CALIPER_NODE_EDITOR=1`.
2. Open any blueprint instrument.
3. Press `⌘B` (`Ctrl+B` off macOS) to enter Build mode.
4. Click **Graph** above the canvas, or press `⌘G` (`Ctrl+G` off macOS), to switch between **Canvas** and **Graph**.

Host edits stay clear of PR `#397` hunks in `page_bar()`. In `src/host/builder/builder_pane.h`, M19 adds `graph_mode()`, `set_graph_mode()`, and `node_editor_enabled()` beside `text_open()`, plus private `draw_graph()` beside `draw_body()`. In `src/host/builder/builder_pane_draw.cpp`, M19 edits only `keys()` and `draw_body()`. The function `keys()` handles `⌘G` and graph delete keys. The function `draw_body()` draws the **Canvas** and **Graph** strip inside `L.canvas` and calls `draw_graph()`.

## Blueprint Nodes and Edges

A pure projection layer (`NodeGraphModel`) maps `caliper_builder::blueprint::Blueprint` (`docs/builder/blueprint-format.md`) into typed nodes and directed edges. Each node holds a stable key `<kind>:<id>` and registers its screen rectangle in `BuilderPane::item_rect()` as `graph:node:<key>` and `graph:pin:<key>:<port>`.

### Graph Nodes

The graph maps seven blueprint categories across left-to-right columns:

- **Catalog Origins (`catalog:<cid>`)**: Read-only `live:`, `table:`, `tensor:`, `feed:`, `metric:`, and `run:` entries with `out` and column pins.
- **Blueprint Sources (`source:<id>`)**: Each `[[source]]` with `catalog`, `sql`, or `from`, `history`, and `[[source.transform]]` steps (`slice`, `reduce`, `normalise`, `window`, `surface`, `path`). Steps with a `Reference` expose `step[i].<key>` inputs.
- **State Variables (`state:<id>`, `state:cursor`)**: Each `[[state]]` (`number`, `integer`, `boolean`, `text`, `range`, `list`) and built-in `cursor` when used, with `write` and `value` pins.
- **Controls (`control:<id>`)**: Each `[[control]]` (`slider`, `button`, `transport`) with `bind` target (`param:`, `action:`, `run:pause`, `value`, `state:`, `cursor`), optional `min`/`max` inputs, and `write`/`value` outputs.
- **Standalone GPU Programs (`program:<id>`)**: One-pass WGSL `[[program]]` records with `ProgramInput::var` inputs, `params` inputs, and one `geometry`, `pixels`, or `tensor` output.
- **Piece Instances (`program:<id>`, `PieceRef`)**: Pinned `library`, `workspace`, or `inline` pieces with reflected `PieceInput` and `params` inputs. Published `Resource` items and `Program::panel` expose output pins.
- **Panels and Entities (`panel:<id>`, `entity:<p>/<path>`)**: Frozen primitives (`series`, `heatmap`, `points`, `histogram`, `table`, `image`, `text`, `scene`) and `ui` panels expose `bind`, program, and `pick` pins. Scene `[[panel.entity]]` records (`points`, `lines`, `surface`) render as companion nodes with geometry slots (`source`, `positions`, `x`, `y`, `z`, `values`, `colors`, `radii`, `height`).

### Graph Edges

The table lists all Blueprint v4 connection mechanisms, their pins, and the blueprint field updated on connect or disconnect.

| Mechanism | Source Pin | Target Pin | Field and Command |
|---|---|---|---|
| Catalog Origin | `catalog:<cid>.out` | `source:<id>.in` | `Source::catalog` (`source.patch`) |
| Source Chain | `source:<parent>.out` | `source:<child>.in` | `Source::from` (`source.patch`) |
| Program Input | `catalog:live:<t>.out`, `program:<src>.<res>` | `program:<dst>.<var\|input>` | `ProgramInput::source`, `Program::bind` (`program.patch`) |
| Live Bridge | `program:<id>.out` (pixels, tensor) | `source:<id>.in` | `Source::catalog = "live:program.<id>"` (`source.patch`) |
| Program Panel | `program:<id>.draw` (`.ui`, `.geometry`) | `panel:<id>.program` | `ProgramOutput::panel`, `Program::panel` (`program.patch`) |
| Panel and Entity | `source:<id>.out` (`.col`), `live:<scene>`, `entity.scene` | `panel:<id>.<slot>`, `entity.<slot>` | `Panel::bind` (`panel.patch`), `Entity` (`entity.set`) |
| State Write | `control:<id>.write`, `panel:<id>.pick` | `state:<id>.write`, `state:cursor.write` | `Control::bind` (`control.patch`), `options.select` (`panel.patch`) |
| Reference | `state.value`, `control.value`, `panel.pick` | `ref:<key>` on transform, slot, option, annotation, text, slider, param | `{ state \| control \| selection }` (`*.patch`, `entity.set`) |

## Lossless Blueprint Round-Trip

The graph owns no private blueprint copy. When `BuilderPane::reread()` sees a new document version, `NodeGraphModel` projects `OpenBlueprint::blueprint` directly. Semantic edits run through `BuilderPane::simulate()` and `BuilderPane::run_plan()` with Session commands: `source.add/patch/remove`, `state.create/patch/remove`, `control.create/patch/remove`, `program.create/patch/remove`, `panel.create/patch/remove`, and `entity.set/remove`. Before commit, `simulate()` runs `apply_blueprint_edit()`, and `Session::Impl::edit_blueprint()` calls `complete_instance()` to check piece dtype, rank, and `ElementLayout`. Invalid drops fail with the validator message and change nothing.

Direct inspection clarifies extension (`x`) support across current handlers. In `src/builder/blueprint/patch.cpp`, `patch_source`, `patch_panel`, and `patch_control` merge `"x"`, and `program_patch` (`program_edit.cpp`) and `state_patch` (`state_commands.cpp`) also preserve `"x"`. But `control_patch` (`control_edit.cpp`) rejects top-level `"x"` with `blueprint.unknown_key`. In `src/builder/commands/command_table.json` (`command_table.cpp`, owned by PR `#305`), `source.patch`, `panel.patch`, `control.patch`, and `program.patch` omit `"x"` under `"additionalProperties": false`, which `CommandRegistry::invoke()` enforces first.

To avoid changes in `src/builder/` and PR `#305` command tables, the editor stores positions in root `Blueprint::x["node_editor"]`:

```toml
x = { node_editor = { version = 1, pos = { "source:probe_logits" = [320.0, 120.0], "panel:class_projection" = [920.0, 120.0] } } }
```

Root `Blueprint::x` holds positions for every node kind, such as catalog origins, `state:cursor`, and scene entities. Every coordinate uses finite numbers inside arrays and objects with no `null` values. That shape passes `$defs/extension` in `src/builder/blueprint/schema/caliper-blueprint-v4.schema.json` and round-trips through `json_form.cpp` and `toml_form.cpp`. A node drag updates `Blueprint::x["node_editor"]`, preserves sibling `Blueprint::x` keys, and sends one `blueprint.set_text` command via `BuilderPane::plan_blueprint_text()`. This matches how `BuilderPane` edits instrument title, description, and renames (`builder_pane.cpp`).

Untouched sections survive every edit: `[instrument]`, `[layout]`, `[provenance]`, `[[piece]]`, `[[panel.annotation]]`, `options`, `history`, and prior `x` keys pass through copy-on-write intact. As `format.h` notes, `to_toml()` writes canonical order and drops `#` comments on save, just as Canvas and Agent edits do. Semantic `Blueprint` equality stays lossless.

On read-only open without a drag, `compute_node_graph_layout()` (`src/host/builder/node_editor_layout.cpp`) places nodes in memory with a deterministic Sugiyama layout in four phases. Read-only open emits zero commands, writes no `x.node_editor` key, and keeps `Document::dirty()` false. The layout uses standard C++17 headers only. As a result, native builds and Caliper Web compute identical coordinates. Large groups of isolated states (more than six) sit in a compact band below the main flow. The algorithm executes four phases in sequence:

1. **Cycle Removal**: The layout treats `panel` pick wires to upstream nodes as feedback arcs and reverses them with swapped pin offsets. It then breaks any other directed cycles with the Eades, Lin, and Smyth (1993) greedy algorithm.
2. **Layer Rank Assignment**: Topological longest-path ranks respect category rank floors and align all panels to the rightmost column. Iterative edge-span reduction (Gansner et al. 1993) pulls upstream nodes toward downstream targets. Multi-rank edges split into virtual dummy vertices across intermediate layers.
3. **Port-Aware Crossing Reduction**: Connected components run independently, largest component first, with up to 24 forward and backward sweeps per component. Sweeps order each layer by port-adjusted neighbor medians (Gansner et al. 1993), adjacent-pair exchange, and single-layer sifting. The final pass restores the minimum-crossing order and records `dummy_nodes` and `edge_crossings` on `NodeGraphLayout`.
4. **Coordinate Assignment**: Four directional passes (Brandes and Köpf 2001) mark Type-1 conflicts, align connected pins horizontally, and compact variable-height blocks. The algorithm balances the four passes, bounds intra-column vertical gaps, shifts the topmost main vertex to `margin_y`, and keeps every node free of overlap.

Saved positions in `Blueprint::x["node_editor"]["pos"]` pin those nodes at their exact coordinates while unpinned nodes avoid them. The **Auto Layout** button stays enabled in the Graph bar. When saved positions exist, **Auto Layout** clears `x.node_editor` in one undo step and frames the graph. When no saved positions exist, **Auto Layout** snaps nodes to the Sugiyama layout and frames the view with zero blueprint commands.

## Undo, Redo, and Saved Instruments

Every graph edit runs through `BuilderPort` (`SessionBuilderPort`) with `CommandOrigin::builder`. Compound gestures such as a catalog-to-panel wire (`source.add` plus `panel.patch`) share one `BuilderPane::run_plan()` group (`builder-<hex>-<n>`). If one step fails, `run_plan()` calls `history.undo` so the gesture stays atomic.

A node drag calls `begin_gesture("graph.move")`, sends updates with one `merge_key`, and ends with `end_gesture()`. Thus a multi-node move becomes one `UndoRecord::kBlueprintChange` step on the Undo/Redo stack (`⌘Z`, `⇧⌘Z`). Graph edits share one journal with Canvas gestures and Agent diffs, and `SessionStateWriter` checkpoints open graphs and history for recovery. Save calls delegate to `BuilderPane::save()` (`instrument.save`) and `save_copy_`, thus bundled originals prompt **Open as Copy** or **Save as Copy** via `InstrumentActions` (`docs/builder/saved-instruments.md`).

## Live Instrument View

The Node Editor observes a live instrument solely through public `Session` and `BuilderPort` APIs, never through `blueprint_runtime.*`, `ui_imgui.cpp`, or `blueprint_page.cpp`. `BuilderPort` adds one optional read-only hook `live_snapshot()`. Fake headless test ports return empty, while `SessionBuilderPort` reads four live views:

- **Catalog Metadata**: Reads `Session::catalog()` (`CatalogEntry` from `AppProviders::frame()` and `LiveCatalog`) to show `dtype`, `shape`, `rate_hz`, `bytes`, and `warnings` on catalog and source nodes.
- **Cursor and History**: Reads `Session::history().cursor()` (`CursorState`: `step`, `first`, `latest`, `live`) to show the active step on `state:cursor` and `history` sources.
- **Live State Values**: Reads `Session::values()` (`ValueStore::value()`) to show current `StateVar` values. Inline edits call `state.set` and `control.set` directly, with no dirty flag and no undo step.
- **GPU Program Status**: Calls `program.status` (`Session::program_host()` and `Session::draw_host()`) to show cadence, `program.over_budget` warnings, and errors on `program` nodes and `operator.<source>.0` steps.

When a person rewires a live instrument such as MNIST, `Session` applies the edit and marks hosts dirty. On the next frame, `Session::reconcile_hosts()` updates `ValueStore`, `DependencyIndex`, `StepHistory`, and `ProgramHost`. The live instrument hot-reloads the rewired graph while the script stays attached.

## Build Plan

M19 ships in four pull requests. Each keeps `CALIPER_NODE_EDITOR=0` by default, passes one independent review, and merges through the merge queue.

| Step | Scope | Key Files | Verification Suites |
|---|---|---|---|
| PR 1 | Design doc, `imnodes`, `CALIPER_NODE_EDITOR` gate, read-only graph, column layout, rect hooks | `design/node-editor.md`, `third_party/imnodes/*`, `registry/env.toml`, generated env files, `builder_pane.cmake`, `builder_pane.{h,cpp}`, `builder_pane_draw.cpp`, `node_editor_{model,layout,draw}.*`, `tests/test_node_editor.cpp` | `mkdocs build --strict -f design/mkdocs.yml`, `sternbild-docs check-headings`, `scripts/registry.py --check`, `caliper_builder_pane`, `caliper_builder_pane_gpu`, `caliper_dashboard_viewer_acceptance`, ASan/UBSan/TSan |
| PR 2 | Node add/delete, wire edit, Properties sync, `x.node_editor`, Undo/Redo, round-trip tests | `node_editor_edit.{h,cpp}`, `node_editor_draw.cpp`, `builder_pane.{h,cpp}`, `builder_pane_draw.cpp`, `tests/test_node_editor.cpp` (all five MNIST blueprints and fixtures) | `caliper_builder_pane`, `caliper_builder_pane_gpu`, `caliper_builder_app`, `caliper_blueprint_instrument_session_tests`, `caliper_dashboard_viewer_acceptance`, ASan/UBSan/TSan |
| PR 3 | Live overlay, inline `state.set`/`control.set`, MNIST live wiring, user guide, license entry | `BuilderPort::live_snapshot()`, `node_editor_live.{h,cpp}`, `node_editor_draw.cpp`, `docs/builder/node-editor.md`, `docs/builder/.nav.yml`, `README.md`, `tests/test_node_editor_live.cpp` | `caliper_builder_pane`, `caliper_builder_pane_gpu`, `caliper_builder_app`, `caliper_instrument_building_acceptance`, `caliper_dashboard_viewer_acceptance`, `mkdocs build --strict`, `sternbild-docs check-headings`, `scripts/check_doc_references.py` |
| PR 4 | Four-phase port-aware Sugiyama layered layout, Brandes-Köpf pin alignment, always-enabled Auto Layout action | `node_editor_layout.{h,cpp}`, `node_editor_draw.cpp`, `tests/test_node_editor.cpp`, `design/node-editor.md`, `docs/builder/node-editor.md` | `caliper_node_editor`, `caliper_builder_pane`, `caliper_builder_pane_gpu`, `caliper_node_editor_mnist_acceptance`, `mkdocs build --strict`, `mkdocs build --strict -f design/mkdocs.yml`, `sternbild-docs check-headings` |
