# Node Editor

The Node Editor shows the open Version 4 blueprint (`caliper_blueprint = 4`) as a directed graph inside Caliper App. It sits beside the Canvas view in the [Builder Pane](builder-pane.md) and edits the same open blueprint document. Every edit runs through the session command layer. As a result, graph edits, canvas gestures, blueprint text edits, and agent calls share one document and one history.

## Feature Gate

The Node Editor stays off by default in the Beta release. Set `CALIPER_NODE_EDITOR=1` before you start Caliper App to turn the feature on ([Folders and Environment](../reference/folders-and-environment.md)). When `CALIPER_NODE_EDITOR` is unset or `0`, Build mode shows only the Canvas view and keeps all default shortcuts unchanged.

## Graph View Access

Open the Graph view from any open blueprint inside a workspace:

1. Start Caliper App with `CALIPER_NODE_EDITOR=1`.
2. Open a blueprint instrument in the workspace.
3. Press `⌘B` (`Ctrl+B` off macOS) to open Build mode.
4. Click **Graph** in the strip above the canvas, or press `⌘G` (`Ctrl+G` off macOS).

Click **Canvas** or press `⌘G` again to return to the Canvas view. The left Sources and Primitives columns, the right Properties column, the Side Chat, and the Blueprint Text strip stay open beside the graph. Click a panel, source, or catalog node to sync focus with the Properties column.

## Graph Nodes and Pins

The graph flows from left to right. Input pins sit on the left edge of each node, and output pins sit on the right edge. Filled pins mark active connections, and hollow pins mark unbound slots. Pin shape marks connection type: circles for data streams, squares for GPU programs and pieces, and triangles for state writes and binding references.

| Category | Blueprint Record | Key Pins |
|---|---|---|
| `CATALOG` | Workspace or live catalog entry (`live:`, `table:`, `tensor:`, `feed:`, `metric:`, `run:`) | `out` and table column outputs |
| `SOURCE` | `[[source]]` with `catalog`, `sql`, `from`, `history`, and transforms | `in`, transform `ref:` inputs, `out` |
| `STATE` | `[[state]]` variable and built-in `cursor` state | `write` input, `value` output |
| `CONTROL` | `[[control]]` (`slider`, `button`, `transport`) | `ref:min`, `ref:max`, `write`, `value` |
| `WGSL` | Standalone GPU `[[program]]` | `inputs` vars, `params`, `geometry` / `pixels` / `tensor` |
| `PIECE` | Pinned piece instance (`library`, `workspace`, `inline`) | Reflected inputs, `params`, resources, `draw` / `ui` |
| `PANEL` | Declarative or `ui` `[[panel]]` | Primitive slots, `+ bind`, `program`, `entities`, `pick` |
| `ENTITY` | Scene `[[panel.entity]]` (`points`, `lines`, `surface`) | Geometry slots, `ref:highlight`, `ref:visible`, `scene` |

Catalog nodes and the built-in `cursor` node are read-only virtual nodes. The editor derives all nodes and wires directly from the [Blueprint Format](blueprint-format.md) document and never keeps a separate graph file.

## Graph Edits and Connections

Drag from an output pin to a compatible input pin to create a wire. Drag a catalog output pin to a panel slot. The editor adds a blueprint source and binds that slot in one atomic step. Every wire edit passes through the blueprint validator before the session commits it. If a connection fails validation, the blueprint stays unchanged and the page bar shows the refusal code with the validator reason in its tooltip.

Edit nodes, wires, and camera pan with direct controls:

- **Disconnect a wire:** Right-click a wire and select **Disconnect**, or select a wire and press `Delete` or `Backspace`.
- **Add a node:** Click **+ Add** in the Graph bar, or right-click empty graph space. Then select a source, state, control, panel, piece, or scene entity.
- **Remove nodes:** Right-click a node and select **Remove**, or select blueprint nodes and press `Delete` or `Backspace`.
- **Pan and frame:** Drag the background with the middle button or `Alt` and the left button to pan. Use the bottom-right minimap to orient large graphs. Click **Reset View** to fit the graph.

## Node Positions and Auto Layout

When you open a blueprint with no saved coordinates, the editor computes a deterministic Sugiyama layout in memory. The layout uses pure standard C++17. As a result, native Caliper App and Caliper Web produce identical graphs. Isolated state bands with more than six variables sit in a compact grid below the main flow. The algorithm uses four phases:

- **Cycle removal:** Panel pick wires to upstream nodes act as feedback arcs, and states stay left of their panels. The layout reverses any other cycle arcs deterministically.
- **Layer rank assignment:** Nodes follow left-to-right dataflow ranks with panels on the right edge. Edge-span reduction pulls upstream nodes toward their targets, and multi-rank wires use virtual dummy corridors.
- **Port-aware crossing reduction:** Connected components run independently with forward and backward sweeps, adjacent swaps, and layer sifting to lower wire crossings.
- **Pin-aligned placement:** Four directional passes (Brandes and Köpf) align connected pins horizontally, bound empty vertical gaps, and keep every node clear of overlap.

The **Auto Layout** button stays enabled in the Graph bar. Click **Auto Layout** after manual drags to clear `x.node_editor` in one Undo step and restore the Sugiyama layout. When no saved positions exist, click **Auto Layout** to align nodes and frame the graph with zero blueprint commands.

## Blueprint Round Trip

When you open a blueprint and do not move nodes, the editor places nodes in memory with the Sugiyama layout. Read-only inspection sends zero commands, writes no layout metadata, and leaves the document clean.

When you drag nodes and release the mouse button, the editor writes finite `[x, y]` coordinates into `x.node_editor` in `.blueprint.toml`. Sibling keys under root `x` and untouched blueprint sections stay intact across every edit. Sections such as `[instrument]`, `[layout]`, `[provenance]`, `[[piece]]`, `[[panel.annotation]]`, `options`, and `history` round-trip with no semantic loss.

## Undo, Redo, and Saved Instruments

Every structural graph edit executes as a command from the `builder` origin. Compound actions, such as a catalog-to-panel connection or a multi-node removal, execute in one command group. If one step in a group fails, the session rolls back the whole group. A multi-node drag commits as one Undo step.

Press `⌘Z` (`Ctrl+Z` off macOS) to undo and `⇧⌘Z` (`Ctrl+Shift+Z` off macOS) to redo. Graph edits, Canvas edits, Properties edits, and Agent changes share one workspace history stack.

Press `⌘S` (`Ctrl+S` off macOS) or click **Save** to write the blueprint to disk. Bundled original instruments stay protected ([Saved Instruments](saved-instruments.md)). When you save edits on a bundled original, Caliper prompts **Open as Copy** or **Save as Copy**. Thus the bundled original stays unchanged on disk.

## Live Instrument Display

When an instrument connects to a live run, the Node Editor reads live metadata from the open session and draws live indicators across the graph:

- **Live catalog metadata:** Catalog and source nodes show live element type, tensor shape, and publish rate in Hz, such as `f32 [512, 10] · 24 Hz`. Streams with catalog warnings display an amber warning badge with full warning text in the hover tooltip. Active live data wires draw with a brighter teal accent stroke.
- **Active step status:** When step history holds steps, the Graph bar and the `cursor` node show `LIVE · step N` while the cursor follows new steps. While the cursor stays on a past step, they show `HELD · step K / N` ([Time Cursor](time-cursor.md)). Sources with `history` also display kept step counts.
- **Live state values and controls:** State nodes show current runtime values for `number`, `integer`, `boolean`, `text`, `range`, and `list` variables ([State and References](state-and-references.md)). Compact inline controls toggle boolean states, step integer and number states within `min` and `max`, cycle text choices, and adjust slider controls ([Controls](controls.md)). These inline controls call `state.set` and `control.set` directly. Inline `button` controls (`run:pause` and `action:<name>`) trigger `run.pause` and `run.action` directly. They update live panels at once with no dirty flag and no Undo entry.
- **GPU program and operator status:** Standalone [GPU Programs](../agents/gpu-programs.md), [Pieces](../agents/pieces.md), and live `surface` or `path` operators show live status badges. Badges indicate `running`, `review`, `waiting`, budget warnings (`WARN`), and errors (`ERR`), with timing and diagnostic lines in the tooltip.

When you connect or rewire pins while a model runs, the session reconciles its program host, step history, and value store on the next frame. Panels hot-reload the new live stream while the training script stays attached.

## Keyboard Shortcuts

| Key | Action |
|---|---|
| `⌘B` | Turn Build mode on or off |
| `⌘G` | Switch between Canvas and Graph in Build mode |
| `⌘Z`, `⇧⌘Z` | Undo and redo in the shared workspace history |
| `⌘S` | Save the open instrument or prompt Save as Copy |
| `Delete`, `Backspace` | Disconnect selected wires or remove selected blueprint nodes |
| `Alt` + drag or middle drag | Pan the graph canvas |

Off macOS, replace `⌘` with `Ctrl`.
