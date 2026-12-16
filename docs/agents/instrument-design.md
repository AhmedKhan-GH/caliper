# Instrument Design

A Caliper instrument answers one question about a live model through direct visual control. Start with the question and its tensors. Choose geometry that makes the answer visible, then place the control on that geometry. Use the interface layer for gestures, motion, layout, and linked views.

A question can ask to see, compare, or explore something in a model or run. For such a question, build a native instrument that answers it. Check it and leave it in the blueprint. Treat “how does the model separate 4s from 9s?” and “show me what conv2 reacts to” as requests for an instrument.

Give a direct answer to a quick factual question such as “what's the loss right now?” You can offer to build an instrument to watch the value over time.

Keep any temporary analysis you write to answer a question as an instrument.

The [Custom Interface Call Card](../reference/ui-call-card.md) lists every public call and its signature. The generator reads the same declarations that the Luau type checker uses. [UI Pieces](../development/ui-pieces.md) defines option records, source bindings, and runtime behavior.

## Design Method

Use these five steps for each new instrument:

1. Restate the question in live tensors, such as `live:probe.images`, `live:probe.labels`, and `live:probe.logits`.
2. Name the one quantity that the person wants to move, such as a projection axis, input stroke, or path position.
3. Find the geometry in which the answer is visible, then give that geometry the largest area.
4. Put the control on that geometry through `canvas.drag`, `canvas.brush`, or `canvas.lasso`.
5. Link every other view in the same frame, and cite the published method with its exact procedure and parameters.

### Real Tensors and Published Methods

Read data through `sources`, source-bound views, or WGSL bridges. A source-bound image or scene sends the tensor directly to the GPU. It avoids a large Luau table. Use `sources.tensor` for script calculations, and cache unchanged data by step or version.

Ground each analytical instrument in a named publication or benchmark. Put the authors, venue, and year in `[instrument].description` and a visible caption. Preserve the published formula, baseline, metric, and parameter schedule exactly. Compare the result with the reference implementation when one exists.

Every numeric bound needs a source: a publication, architecture constant, mathematical identity, measurement, or hardware constraint. Mark estimates as estimates. An invented range does not become valid through an "exploratory" label. For example, MNIST input normalization uses `0.1307` and `0.3081`.

Never embed model outputs or dataset tensors as literal Luau tables. Use live tensors or dynamic `run.eval` batches. Keep the published procedure when you adapt its geometry to a new display.

### Controlled Quantity

Name the quantity before you choose widgets. A stroke changes the input image. A projection handle changes the basis. A scrubber changes the interpolation parameter or displayed step. The person must see that quantity and its effect during motion.

Use read-only `run.eval` for custom model inputs. Large inputs can use a buffer or source slot instead of a number array. Keep the latest valid scores visible while the next request runs. Update those scores when a matching reply arrives. Separate batched sweep results from single-input replies by their shape and request state.

### One Question and One Decisive Visual

Choose `canvas` for custom geometry, `plot` for coordinates with axes, and `scene` for spatial data. The full vector surface works inside each scope. Set its coordinate space explicitly when a mark uses plot units, world units, or pixels.

Use `ui.area` to place fractional regions and inset views. Use `anim.value` or `anim.vec2` to move between states, and use `anim.settled` to detect completion. Caliper owns motion across frames. Use `axis`, `colorbar`, `legend`, `class_bars`, and `tensor_view` for standard visual parts.

Keep companion panels tied to the primary question. Use a separate instrument for a separate question.

### Continuous Control

Use host gestures for handles and regions. `canvas.drag` owns capture, release, Escape, constraints, and snapping. `canvas.brush` and `canvas.lasso` return enclosed script-mark keys. These gestures also work inside plot and scene scopes.

Raw `canvas.input` and `canvas.local_pointer` remain available for gestures that need custom logic. Freehand painting is one example. A stroke writes pixels along a path, and a host handle drag does not replace that operation.

Connect motion directly to state, picks, the cursor, or model evaluation. A deferred Apply button prevents immediate feedback. Use `cmd.run` for commands that need the command queue. Use direct state and pick calls for continuous visual updates.

[](){#same-frame-linked-view}

### Linked Views

Give related marks the same key space and row key. Source-bound marks use their source as the default key space. `picks.hovered` and `picks.selection` expose the shared result and its version. Update dependent geometry when the version changes.

Use `state.set` for a shared parameter and `cursor.set` for a shared step. A source transform can slice data with `{ state = "selected_digit" }`. Live companion panels read accepted updates on their next eligible draw. Offscreen gesture replay checks the visible result in the frame of the input event. See [Complete Frames](../development/ui-pieces.md#complete-frames).

The native check does not establish browser parity. In Caliper Web, `ctx.viewer_only` is true and `cmd.run` sends no commands. Thus an instrument that needs `run.eval` needs Caliper App. Check browser behavior separately before you promise it.

A piece reads `ctx.run_state` to see the run state: `none` (attached, before the first step), `running`, `pausing`, `paused`, `stepping` or `finished`. The field is nil when no script is attached, and the field is nil after the run's script exits or fails. In Caliper Web the field is also nil when the panel's instrument is not the open document. Do not treat nil as `none`.

### GPU Mark Selection

Give GPU views and script marks the same key space and numeric row keys. GPU views share one selection mask within each backend.
Use `picks.count` for the selected count, `picks.mask` for packed bits, and `picks.is_selected` for membership.
The count and mask calls also return the snapshot version. Native snapshots update in the gesture frame. Browser snapshots arrive asynchronously.

Use brush or lasso for regions that include occluded marks. Custom draw pieces need `pick.position` for region selection.
Without that function, they retain hover and click support. Use `pick@2` to read the shared mask in WGSL.
Include each dependent area in gesture replay, and check browser behavior separately.

### Complete Source Frames

Bind every required source. Each timed source supplies its latest complete publication at or before the cursor step. A `live:eval.*` source is timed only when `history` is positive. If `history` is absent or zero, the source supplies its newest reply at any cursor step. A UI piece can request its first evaluation while its `live:eval.*` sources are empty.

The loading gate waits for all required sources and GPU uploads before it shows the first complete frame. On later requests, the last complete frame and its controls stay visible until the next frame is ready. If a required source is unavailable, the empty state shows its name.

Retained steps reuse resident GPU data within the history and memory guards. A UI panel with step-stamped sources commits cursor writes after its complete frame. Its labels and scene then change together on the next frame.

`blueprint.check` returns `ok` as `false` while any panel has `loading` or `partial_frame` set to `true`. This check includes frames from gesture replay. Check `shown_step`, `loading`, and `partial_frame` in the results. Resolve `blueprint.lint_partial_frame` before reveal.

## Reference Examples

The [MNIST workspace](../examples/mnist.md) supplies these reference instruments. Open the nearest geometry, then replace its question-specific logic and data bindings. Preserve the cited method and verify each changed interaction.

| Exemplar | Question | Geometry and Control |
|---|---|---|
| Class Separation | When do the ten classes separate? | Handles on a class projection |
| Stroke Evidence | Which features respond to a stroke? | Input image as a freehand control |
| Decision Boundary | Where between two digits does the class flip? | Blend control with an interpolated crossing mark |
| Digit Occlusion | Which region changes the predicted class? | Movable occlusion square with linked scores |
| Spatial Robustness | Which rotations and shifts keep the prediction? | Image translation handle with a consistency map and a loss landscape |

The source blueprints live under `examples/mnist/instruments/`. Their UI pieces live under `examples/mnist/pieces/`. Class Separation uses the method from Li, Zhao, and Scheidegger, *Visualizing Neural Networks with the Grand Tour*, Distill, 2020. Use that method's basis and orthogonalization procedure when you adapt the projection.

## Chart Grid Patterns to Avoid { #dashboard-patterns-to-avoid }

Avoid separate charts that force the reader to assemble one answer across unrelated scales. Put related values in one geometry or use tabs for secondary detail. A table can support a geometric view, but discrete filters alone do not make an instrument.

Avoid banks of sliders without a visual target. Place a handle on the quantity it controls. Keep buttons for discrete actions and use continuous control for continuous quantities. The chart, button, and table lints emit design warnings with remedies, and the panel limit stays an error.

## Layout and Readability

Use Sternbild colors through `theme`, including `theme.series_color`, `theme.colormap`, and `theme.with_alpha`. Use `theme.pad`, `theme.gap`, `theme.space_1`, `theme.space_2`, `theme.space_3`, and `theme.row_height` for layout spacing. Numeric data coordinates and content dimensions remain valid.

Measure labels with `canvas.text_size` and keep them inside their region. Prefer theme text sizes. Explicit sizes must stay at least 9 logical pixels. Give a heatmap a scale or colorbar, and keep control marks legible across the full color range.

Draw a defined state for absent, empty, non-finite, constant, and truncated data. Name a missing source and the action that supplies it. Keep valid evaluation results visible during a later request.

Use the [resource limits](../development/ui-pieces.md#resource-limits) as runaway guards. A guard preserves the last good frame, retries after collection, then shows an error card if the retry fails. The 16 ms rule is a check of frame quality. No time limit stops a slow frame: it draws and shows the slow-frame mark.

## Offscreen Self-Check

Stage each draft before its first display. Use this verification sequence:

1. Create or replace the blueprint with `staged: true`.
2. Run `piece.check` on each piece, fix every error, and inspect each design warning.
3. Prime required evaluation sources with a valid input.
4. Run `blueprint.check` with gestures, two sizes, and bad-data probes.
5. Inspect each image and design warning, then fix every error before reveal.

For example, use this check request after you replace the panel ID and gesture coordinates:

```json
{
  "check_sizes": true,
  "check_bad_data": true,
  "reveal": false,
  "gestures": [
    {"op": "drag", "panel": "primary", "fx": 0.3, "fy": 0.5,
     "fx2": 0.7, "fy2": 0.5, "expect_linked_change": true},
    {"op": "settle"}
  ]
}
```

`check_sizes` adds 960×600 and 1440×900. An explicit `sizes` array selects other dimensions. The `checks` array reports each size and fixture. Bad-data probes replace resolved slots with empty, NaN, constant, and oversized data. Expected empty and NaN inputs stay in those reports. Runtime errors, clipped text, overlapping text, and blank content still fail the check.

Replay returns an image and `linked_changed` for each step. A broken link emits `blueprint.lint_broken_link`. The linked-change assertion also accepts a companion `ui.area` within a writer panel. It excludes writer pixels that cover a companion area. Each dependent companion area must update on each changed input frame. An unrelated animation cannot satisfy this check.

The checker also reports peak heap, post-GC heap growth, and the highest use of each guard. Four heap samples, 20 frames apart, detect sustained growth above the 2 KiB allowance. This bounded check does not replace the longer exemplar soak test.

Each panel targets its declared quality budget, up to 16 ms. A slow-frame warning reports the measured time, the budget, and a remedy. Runtime errors block reveal. Timing tests use a deterministic clock. Reference images live in `tests/gallery/`. Native and browser suites verify their respective render paths.

Reveal only after `ok` is true and every image shows the intended result. Update the pin hash after a piece changes. Keep concurrent MCP calls at four or fewer.

## UI Lint Rules

The tools apply the UI lint rules with token and gesture checks. Fix each error from `piece.check` and `blueprint.check` at its reported source location before reveal. Design warnings do not block reveal, but inspect each warning to improve layout and typography. Use the generated [refusal-code reference](../reference/refusal-codes.md) for the complete code list.

Each `lint` item in `blueprint.check` carries a `severity` field with the value `error` or `warning`. Correctness lints use `error`, set `ok` to `false`, and keep a staged blueprint offscreen. Design lints use `warning` and leave `ok` as `true` when no error is present. Each warning stays in the result and states a concrete one-step remedy with its source citation. The review card also displays design warnings before the person approves an edit.

Token checks resolve immutable aliases and numeric colors in any notation. They leave reassigned aliases and computed colors unclassified. Manual capture requires a press, coordinate movement under capture, and release. The rule uses behavior, not variable names. Pixel writes, retained stroke samples, and direct path strokes remain legal. Helper calls and ambiguous control flow can escape static checks, thus review those cases with gesture replay.

| Code | Severity | Condition |
|---|---|---|
| `piece.ui_lint_empty_panel` | `error` | No visible output |
| `piece.ui_lint_unreadable_text` | `error` | Explicit text size below 9 pixels |
| `piece.ui_lint_stock_chart_stack` | `warning` | More than two stock plots without custom geometry |
| `piece.ui_lint_button_panel` | `warning` | Button deck or sliders without a geometric view |
| `piece.ui_lint_discrete_filter_table` | `warning` | Discrete table selection without a continuous visual control |
| `piece.ui_lint_baked_data` | `error` | More than 128 numeric constants in one table |
| `piece.ui_lint_raw_color` | `warning` | Constant color in a draw or style position |
| `piece.ui_lint_raw_spacing` | `warning` | Pixel constant where a spacing token fits |
| `piece.ui_lint_manual_drag` | `warning` | Manual handle or region capture state |
| `blueprint.lint_no_continuous_link` | `warning` | No continuous control with a linked view |
| `blueprint.lint_broken_link` | `error` | Linked pixels fail to update in the event frame |
| `piece.ui_lint_text_clipped` | `error` | Text extends beyond its clip rectangle |
| `piece.ui_lint_text_overlap` | `error` | Distinct text items overlap |
| `blueprint.lint_empty_render` | `error` | Blank content area |
| `blueprint.lint_partial_frame` | `error` | Candidate frame cannot be retained safely |
| `piece.ui_lint_slow_frame` | `warning` | Frame exceeds its quality budget |
| `piece.ui_lint_heap_growth` | `error` | Sustained post-GC heap growth beyond the allowance |
