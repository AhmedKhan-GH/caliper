# Instrument Design

A Caliper instrument answers one concrete question about a live model through direct visual manipulation. Both people and AI agents follow this method to turn one question into a blueprint and its pieces. Do not ask the user for a widget list, chart types, or panel counts. Restate the question in terms of live tensors, choose one primary visual, and add continuous control. Then link companion panels on the same frame. This page states the design method, examines three MNIST instruments, lists anti-patterns, gives layout rules, and lists UI lint rules.

## Design Method

The method turns one question about a live model into a focused instrument in four steps. Each step links the question directly to real tensors, continuous gestures, and same-frame updates. Follow all four steps in order before you save a piece or blueprint.

### One Question and One Decisive Visual

Restate the user question in one clear sentence first. Identify the live tensors, series, or evaluations that answer it. Choose one primary geometric visual that makes the answer immediately visible. Give that primary visual the largest layout share, as [UI Principles](../development/ui-principles.md#layout) specifies.

Keep every blueprint at most `4` panels in total. Companion panels exist only to serve that primary visual with detail or context. A wall of five or more panels is data slop because the reader hunts across separate scales. Human working memory holds about four items at once (Cowan, *Behavioral and Brain Sciences* 24(1):87-114, 2001). Thus four panels form a hard ceiling, and a second question belongs in another blueprint or tab.

Match the primary visual to the geometry of the question. Use a GPU viewport through `scene.begin` with `scene.points`, `scene.lines`, or `[draw]` WGSL programs for spatial embeddings. Use a 2-D vector surface through `canvas.begin` for freehand pads, activation mosaics, and custom diagrams. Use `plot.begin` when custom overlays (`plot.draw_*`) and drag handles (`plot.drag_*`) make the axes interactive.

### Continuous Control

Every instrument needs at least one continuous control tied directly to its visual or parameter domain. Direct manipulation replaces form input with continuous motion whose effect appears on every frame (Shneiderman, 1983). Choose a gesture that fits the data:

- **Time-cursor scrubbing:** Move across snapshots in `StepHistory` through `cursor.set`, `cursor.step`, `cursor.follow()`, or a `transport` control.
- **2-D spatial and handle drags:** Drag handles in `scene.begin` (`interactive = false`) or in `canvas.begin` with `canvas.local_pointer()`.
- **Plot drag handles:** Drag guides, points, or regions over axes with `plot.drag_line_x`, `plot.drag_line_y`, `plot.drag_point`, and `plot.drag_rect`.
- **Freehand drawing:** Paint or erase strokes on a `canvas.begin` surface with `canvas.image` and evaluate each change.

Discrete buttons that filter a table or apply a deferred slider do not qualify as continuous control. A slider paired with an `Apply` button withholds feedback during motion and breaks direct manipulation. Wire every continuous gesture straight into live state, cursor position, or model evaluation.

### Same-Frame Linked View

Wire every continuous control to a same-frame linked view across panels, derived sources, and GPU geometry. In Caliper App, `state.set`, `picks.select`, and `cursor.set` write directly to `ValueStore`, linked selection, and `StepHistory` before scene panels draw. As a result, sibling `ui.luau` panels, `[[source.transform]]` slices, `scene.*` geometry, and `[draw]` WGSL programs update on the same frame. In Caliper Web, those calls stay local and update WebGPU views on the next frame. These direct writes create zero review cards, zero `CommandJournal` entries, and zero undo steps ([UI Pieces](../development/ui-pieces.md#same-frame-continuous-channel)).

Use derived blueprint sources to link sibling panels without extra copies. A `[[source]]` with `op = "slice"` and `index = { state = "<id>" }` slices one item whenever `state.set` runs. Chain `op = "window"` before `op = "slice"` on a `history` source for one item trajectory across training steps ([Pieces](pieces.md#script-tensor-bridges-and-step-trajectories)). Reserve `cmd.run` calls such as `run.pause` and `run.set_param` for script mutations that belong in `CommandQueue`.

To evaluate custom inputs during pointer drags, call `cmd.run("run.eval", { values = ..., shape = ... })`. The command accepts up to `16,384` finite `float32` elements in `values` and an optional `shape` of 1 to 8 integers. Because `run.eval` has `effect = "read"`, it runs with zero review cards under `torch.no_grad()` and leaves training state intact. `RunControls` keeps one request in flight and applies single-slot coalescing, thus newer drags overwrite one queued slot. Each reply publishes `live:eval.*` sources (`live:eval.input`, `live:eval.output`, `live:eval.probs`, and `live:eval.<module>.act`), and every panel reads them immediately ([Read-Only Model Evaluation](run-control-and-events.md#read-only-model-evaluation)).

Retain the latest `live:eval.*` output across frames during continuous drags, as `digit_draw_pad@1` and `morph_boundary_stage@1` do. Store each new reply (such as `last_probs`) in module-local Luau state and render it on every frame. That cached output stays visible while the next coalesced `run.eval` request runs. After the first reply arrives, never clear or hide a live chart or show a placeholder during motion.

Compute multi-point curves and grids dynamically at runtime inside `ui.luau` with batched `cmd.run("run.eval", { shape = { B, 1, ... }, values = ... })` calls. One batch holds up to `16,384` `float32` elements, for example `20` images of size `28x28`. Send the next batch after each reply arrives, and run the sweep again when the selected input or step changes. Separate multi-item sweep batches from single-item drag replies by output length (`#probs.values`). As a result, both views stay locked to the same live model step. Never bake precomputed model outputs or dataset tensors as literal tables in `ui.luau` (`piece.ui_lint_baked_data`).

### Real Tensors and Published Methods

Ground every visual in real model tensors and published methods. Read live tensors through `sources.tensor`, `sources.series`, or WGSL bridges (`live:program.<id>`), or read `live:eval.*` from `run.eval`. Tensors published through `caliper.publish` (`live:probe.images`, `live:probe.labels`, `live:probe.logits`) bind directly as `inputs` of WGSL `program.create` bridges (`live:program.<id>`). Those device tensors do not appear in `catalog.list` or `catalog.describe` until a compute bridge publishes them. Never synthesize fake curves, mock activations, or static baked snapshots (`piece.ui_lint_baked_data`). Keep every `sources.tensor` read below `65,536` values (`kTensorValuesMax`) with a `[[source.transform]]` slice or a WGSL bridge.

Base every analytical instrument on a named published method or benchmark. Cite that publication with authors, venue, and year in `[instrument].description` and in a visible panel caption. Copy the exact mathematical formula, baseline value, metric definition, and parameter values or benchmark schedules verbatim. For example, a mean baseline on MNIST uses `0.1307` (`0.0` in normalized space) rather than unnormalized zero. The Grand Tour instrument follows Mingwei Li, Zhenge Zhao, and Carlos Scheidegger, *Visualizing Neural Networks with the Grand Tour*, Distill, 2020. It starts from the `10x10` orthogonal Fourier DFT basis on `r = sqrt(0.2)` and orthonormalizes rows with Modified Gram-Schmidt during axis drags.

Disclaimers such as `"exploratory"`, `"test choice"`, or `"illustrative"` never excuse invented formulas, unreferenced ranges, or ad-hoc window sizes. Every numeric bound, step schedule, or constant in `[state]` and `ui.luau` needs a documented source. Valid sources are a named publication, an architecture constant (such as kernel size or stride), a mathematical identity, or a hardware cap. For MNIST, input normalization uses the published constants `0.1307` and `0.3081`. When a published benchmark covers the active dataset (such as `28x28` grayscale digits), use its exact definitions and parameter schedule. A spatial method adapted from larger images must preserve its exact image-fraction or receptive-field scale and state that derivation beside the citation.

## Reference Examples

The built-in MNIST workspace (`examples/mnist/`) ships three reference instruments in `examples/mnist/instruments/` and eight UI pieces in `examples/mnist/pieces/` ([MNIST](../examples/mnist.md)). Each instrument applies the design method to the live MNIST network (`Net`) with no script edits.

### Grand Tour

Grand Tour (`examples/mnist/instruments/grand_tour/grand_tour.blueprint.toml`) answers two linked questions about the live MNIST model. It shows when the ten digit classes separate in the 10-D softmax simplex during training and which test digits stay confused. Its layout places two panels above a `step_transport` cursor bar and a `run_pause_btn` control. The primary panel (`class_projection`, 68% width) runs `examples/mnist/pieces/mnist_class_axes/1/ui.luau`. The companion panel (`digit_inspector`, 32% width) runs `examples/mnist/pieces/mnist_digit_inspector/1/ui.luau`.

Inside `class_projection`, `scene.begin` renders 512 probe digits through `scene.points` (`points@1`) and the selected trail through `scene.lines` (`lines@1`). It also draws ten class-axis handles on the equal-weight circle `r = sqrt(0.2)`. Four one-pass WGSL bridges copy `live:probe.logits` (`history = 1024`), `live:probe.labels`, and two halves of `live:probe.images` into blueprint sources. Derived sources slice the selected trajectory and stitched `28x28` image through `{ state = "selected_digit" }`:

```toml
[[source]]
id = "digit_trajectory"
from = "probe_logits"
  [[source.transform]]
  op = "window"
  steps = 512
  [[source.transform]]
  op = "slice"
  axis = 1
  index = { state = "selected_digit" }
```

Grand Tour pairs two continuous gestures with same-frame selection. A person drags any class-axis handle (`0..9`) with `interactive = false` on `scene.begin` to rotate the `10x10` basis via Modified Gram-Schmidt. A person also scrubs the vector step timeline through `cursor.set`. A click on any GPU point in `class_projection` writes `selected_digit` and updates linked picks on the same frame. A click on any cell of the confusion matrix (`plot.heatmap`) in `digit_inspector` writes that same `selected_digit` state:

```luau
-- Rotate the 10x10 basis during a class-axis drag (mnist_class_axes/1/ui.luau)
local wx, wy, _wz = scene.pixels_to_world(mx, my, 0.0)
if rotate_basis_for_drag(basis, dragging_axis, wx, wy) then
	basis_ver += 1
end

-- Link GPU point picking to the sibling inspector on the same frame
if dragging_axis == nil and nearest_axis == nil and inp.pick ~= nil and inp.pick.entity == "digits" and inp.pick.index ~= nil then
	local picked = math.clamp(math.floor(inp.pick.index), 0, math.max(0, cached_n - 1))
	state.set("selected_digit", picked)
	picks.select({ entity = "digits", index = picked })
end
```

Both pieces read `selected_digit`, `projection_space`, and `cursor.get()`. As a result, the 512-point simplex, the selected trail, and the stitched `28x28` `ui.image` stay locked together. The 10-class bars, the confusion cell highlight, and the tabbed metric curves also match that exact digit and step.

### Draw

Draw (`examples/mnist/instruments/draw/draw.blueprint.toml`) answers how each layer of the MNIST network responds to a hand-drawn digit. Its layout holds four panels: `draw_pad` (26% width) on the left beside `conv_layers`, `pool_inspector`, and `dense_layers` on the right. The primary piece (`examples/mnist/pieces/digit_draw_pad/1/ui.luau`) renders a `28x28` pad through `canvas.begin("digit_pad", ...)`, a prediction banner, and 10-class bars. `examples/mnist/pieces/conv_layer_maps/1/ui.luau` displays pooled `conv1` (`32x26x26`) and `conv2` (`64x24x24`) feature mosaics. Companion pieces render zoomed channel detail and `3x3` `conv1` filters (`pool_and_channel_detail@1`) plus `fc1` and `fc2` responses (`dense_layer_response@1`).

Freehand drawing and erase strokes provide the continuous gesture. While the pointer moves across `digit_pad`, `canvas.local_pointer()` paints smooth segments (`paint_segment`) into the `28x28` buffer. Each modified stroke normalizes all `784` pixels with `0.1307` and `0.3081` and calls read-only `run.eval`:

```luau
-- Normalize the 28x28 canvas and run coalesced read-only evaluation (digit_draw_pad/1/ui.luau)
local function submit_eval(): ()
    for i = 1, 784 do
        normalized[i] = (pixels[i] - MNIST_MEAN) / MNIST_STD
    end
    cmd.run("run.eval", { shape = { 1, 1, 28, 28 }, values = normalized })
    eval_count += 1
    adopted_initial = true
    awaiting_own_eval = true
    idle_time = 0.0
end
```

Each `run.eval` reply publishes `live:eval.input`, `live:eval.probs`, and layer tensors from `conv1` through `fc2` with zero review cards. All four panels update on the same evaluation frame through `sources.tensor`. A click on any tile in `conv_layer_maps@1` links directly to `pool_inspector` through shared state:

```luau
-- Select a convolutional feature map on click (conv_layer_maps/1/ui.luau)
if lp.pressed or inp.clicked then
    state.set("selected_layer", layer_id)
    state.set("selected_channel", hch)
end
```

### Morph

Morph (`examples/mnist/instruments/morph/morph.blueprint.toml`) answers where the MNIST network flips its class prediction between two test digits. Its layout holds two panels: `digit_selector` (28% width, `morph_digit_selector@1`) and `morph_stage` (72% width, `examples/mnist/pieces/morph_boundary_stage/1/ui.luau`). Two WGSL programs (`probe_digit_bank` and `probe_digit_meta`) pack 80 probe digits into a `280x224` atlas and `[80, 4]` metadata tensor.

The primary panel displays a hero comparison canvas beside a 9-frame filmstrip, a boundary plot, and 10-class bars. The hero canvas shows start digit A, live `x(alpha)`, flip chimera `x(alpha*)`, `B - A` delta, and target digit B. A person drags `plot.drag_line_x` across the probability, logit-margin, or `fc1` drift plot to scrub `alpha`. A person can also drag the `morph_rail` bar on the hero canvas or move the `Morph alpha` slider:

```luau
-- Drag alpha directly on the decision-boundary plot (morph_boundary_stage/1/ui.luau)
local drag_a, dragged = plot.drag_line_x(1, cur_alpha, { color = theme.text, thickness = 2.0 })
if dragged then
    playing = false
    cur_alpha = math.clamp(drag_a, 0.0, 1.0)
    state.set("morph_alpha", cur_alpha)
end

-- Dispatch live single-image evaluation at the dragged alpha
local function submit_live_eval(live_alpha: number, mode: string): ()
    local buf: { number } = table.create(784, 0.0)
    write_morphed(live_alpha, mode, buf, 0, true)
    cmd.run("run.eval", { shape = { 1, 1, 28, 28 }, values = buf })
    last_sent_live_alpha = live_alpha
end
```

When the digit pair or mode changes, `morph_boundary_stage@1` runs a three-pass `run.eval` sweep (batch sizes 16, 13, and 12). That adaptive sweep locates exact logit crossings `alpha*`. During live drags, `state.set("morph_alpha", cur_alpha)` updates `x(alpha)` immediately while `submit_live_eval` refreshes `live:eval.probs` and `live:eval.output`. Calls to `state.set` for `flip_alpha`, `flip_from`, `flip_to`, `flip_prob`, `flip_slope`, and `flip_count` update `digit_selector` on the same frame.

## Dashboard Patterns to Avoid

An instrument differs sharply from a generic metric dashboard. Tufte argues for high data-ink ratios and unified comparisons over chrome (*The Visual Display of Quantitative Information*, 2001). Shneiderman defines direct manipulation with continuous visual objects (*Direct Manipulation: A Step Beyond Programming Languages*, IEEE Computer 16(8):57-69, 1983). Cowan puts working-memory capacity near four chunks (*Behavioral and Brain Sciences* 24(1):87-114, 2001). Avoid four dashboard anti-patterns that break these rules:

- **Multi-chart stacks:** Do not stack `3` or more stock `plot.begin` charts without `canvas`, `scene`, or `plot.drag_*` geometry. Move secondary curves into tabs, as `mnist_digit_inspector@1` does for `Accuracy`, `Loss`, and `Digit Trace`.
- **Button decks and deferred-apply sliders:** Do not build a deck of `Pause`, `Step`, and `Resume` buttons for run control. Do not pair a slider with an `Apply` button. Direct manipulation updates `state.set`, `cursor.set`, or `run.eval` during each drag.
- **Discrete click-filtered tables and image grids:** Do not pair `picks.selection` with `ui.begin_table` or a static image grid alone. Every table or grid requires a primary `canvas`, `scene`, or draggable plot surface.
- **Panel walls and fader banks:** Do not place more than `4` panels in a blueprint. Do not place more than `2` sliders in a panel with no geometric view. More than four panels splits focus past the four-item limit, and fader banks turn exploration into a form.

## Layout and Readability

Legible typography, measured labels, non-empty panels, and strict frame budgets keep instruments readable across displays. Keep every explicit `canvas.text` size inside `9.0` to `72.0` logical pixels. The `9.0` pixel floor follows `ISO 9241-303:2011` legibility bounds, and `72.0` pixels is an estimate for display text. Prefer Sternbild theme tokens (`theme.ui_size = 15`, `theme.small_size = 13`, and `theme.mono_size = 13`) over hard-coded numbers. Thus text scales cleanly with `theme.text_scale`.

Measure dynamic text with `canvas.text_size(text, opts)` before you place labels or hover badges. Both `conv_layer_maps@1` and `pool_and_channel_detail@1` measure each badge and clamp its coordinates inside the canvas rectangle to prevent clipping and overlap. The offscreen layout check flags rendered text that extends past its clip rectangle by more than `2.0` logical pixels (`kLintTextClipTolerancePx`). It also flags distinct text items in the same region whose inset bounding boxes overlap by `0.25` or more (`kLintTextOverlapRatioMin`). Read `ui.avail_size()` to compute proportional panel dimensions rather than fixed pixel sizes. Check every layout at two window sizes, such as `1440x900` and `2560x1440` ([UI Principles](../development/ui-principles.md#layout-checks)).

Custom `canvas` heatmaps and overlays need clear scales and high-contrast markers. Give every custom `canvas` heatmap an explicit numeric scale or colorbar. Draw interactive cursors and handles over colormaps with a dark outer stroke and a light inner stroke. Offset those markers from centered cell text to preserve legibility across all colormap tones.

Emit visible output on every frame, even before the first tensor arrives. A `draw(ctx)` call that returns early with no `ui`, `plot`, `canvas`, or `scene` output creates a blank panel. Show a short status label such as `Waiting for probe batch` until real tensors arrive.

Keep `[ui]` `frame_ms` at or below `16.0 ms` (`ui.frame_ms <= 16.0 ms`, `piece_limits::kFrameMsMax`). The default watchdog is `4.0 ms` per panel, thus four UI panels fit inside one `16.67 ms` 60 Hz frame. Cache static tensors such as probe labels and digit atlases once in module-local Luau tables. Recompute projections only when data, basis, or selection versions change.

Each UI piece VM enforces a heap cap of `8 MiB` (`8,388,608` bytes, `kMemoryBytesMax`), and an overrun stops the panel with `program.ui_over_memory`. `sources.tensor(slot)` allocates a new Luau table on each call. Thus read static bridge tensors once per step change rather than on every 60 Hz frame. Accumulate summary counts in compact numeric arrays or WGSL compute passes rather than thousands of per-item tables.

## Offscreen Self-Check

Verify every new or replaced instrument offscreen before the person sees it. Stage drafts offscreen, check every piece statically, and render every panel offscreen with `blueprint.check`.

Follow this verification loop for every instrument:

1. Open or replace the draft with `staged: true` in `blueprint.new` or `blueprint.set_text`. While the draft stays staged, edits leave the live display untouched.
2. Validate each UI or WGSL piece with `piece.check` before you pin it. Fix every syntax error and UI lint finding immediately.
3. When a panel reads `live:eval.*` outputs, call `run.eval` once with a valid input tensor. This call primes live evaluation sources before the offscreen check.
4. Call `blueprint.check` (MCP tool `blueprint_check`) at the target viewport size, such as `1440x900`. The command renders every panel at its exact layout rectangle over three settle frames.
5. Inspect the returned PNG images and telemetry fields (`runtime_errors`, `missing_sources`, `empty_sources`, `nan_values`, `clipped_text`, `overlapping_text`, `total_frame_ms`, and `lint`).
6. Fix every fault and run `blueprint.check` again until `ok` is `true`. When `ok` is `true` and `reveal` is `true`, the app displays the verified instrument.

`blueprint.check` returns `ok: true` only when all checks pass. Schema validation must succeed, and at least one panel must exist. Runtime errors, non-finite values, clipped text, overlapping text, and non-eval missing or empty sources must stay empty. Every panel must finish within `16.0 ms` (or its `ui.frame_ms` cap), and `lint` must hold zero items.

`piece.check` returns `"hash": "sha256:..."` for inline `[[piece]]` pins. Call `program.patch` to update the pin hash whenever `[piece.files].ui` changes. Caliper API queues at most `8` pending requests and returns `mcp.app_busy` above `8`. Thus agents must keep concurrent Caliper MCP calls at `4` or fewer.

## UI Lint Rules

`piece.check`, `blueprint.validate`, and `blueprint.check` run static and rendered UI lint checks before first display. Six piece codes check `ui.luau` syntax, baked snapshots, and dashboard anti-patterns. Two blueprint codes check panel count and continuous links, and three rendered codes check offscreen layout. Resolve every lint diagnostic before you reveal or save an instrument.

| Code | Checker | Condition | Resolution |
|---|---|---|---|
| `piece.ui_lint_empty_panel` | `piece.check` | `draw(ctx)` emits no visible `ui`, `plot`, `canvas`, or `scene` output | Render the primary visual or a status label on every frame |
| `piece.ui_lint_unreadable_text` | `piece.check` | Explicit text size falls below `9.0` or above `72.0` logical pixels | Use `theme.ui_size`, `theme.small_size`, `theme.mono_size`, or `9.0..72.0` |
| `piece.ui_lint_stock_chart_stack` | `piece.check` | Piece stacks `3` or more stock `plot.begin` charts without `canvas`, `scene`, or `plot.drag_*` geometry | Replace stacked charts with one geometric visual or move secondary curves into tabs |
| `piece.ui_lint_button_panel` | `piece.check` | Piece calls more than `2` run-mutation commands, places more than `2` sliders without a geometric view, or puts buttons in a loop without geometry | Replace buttons and apply forms with direct manipulation on a `canvas`, `scene`, or draggable plot |
| `piece.ui_lint_discrete_filter_table` | `piece.check` | Piece pairs `picks.selection` with `ui.begin_table` and no geometric surface | Drive the table from a primary geometric panel or use a spatial view |
| `piece.ui_lint_baked_data` | `piece.check` | Table literal embeds more than `128` numeric constants | Read live tensors through `sources.tensor` or WGSL bridges and run dynamic `run.eval` batches |
| `blueprint.lint_panel_wall` | `blueprint.validate` | Blueprint declares more than `4` panels, or stacks more than `2` stock non-UI panels without a `scene` or `ui` geometric view | Focus on one question with one primary panel and at most `3` companion panels |
| `blueprint.lint_no_continuous_link` | `blueprint.validate` | Blueprint lacks a continuous gesture or same-frame state, pick, cursor, or `run.eval` link | Add a continuous drag, scrub, or drawing gesture wired to a linked view |
| `piece.ui_lint_text_clipped` | `blueprint.check` | Rendered text extends past its active clip rectangle beyond `2.0` logical pixels | Measure labels with `canvas.text_size`, wrap or truncate text, or clamp badge coordinates |
| `piece.ui_lint_text_overlap` | `blueprint.check` | Two distinct rendered text items collide in the same region with overlap ratio at least `0.25` | Offset adjacent labels, hide dense ticks, or place detail inside hover tooltips |
| `blueprint.lint_empty_render` | `blueprint.check` | Offscreen panel rendering produces a blank content area with no visible primitives or pixel contrast | Draw the primary visual or a waiting-state label on every frame |
