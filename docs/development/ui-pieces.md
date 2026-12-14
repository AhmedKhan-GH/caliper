# UI Pieces

UI pieces are sandboxed Luau scripts that draw custom interactive panels each frame in Caliper App and Caliper JS. Each UI piece adds a fourth file, `ui.luau`, to the piece folder format. Its script drives an immediate-mode interface over Dear ImGui, ImPlot, a clipped 2-D draw list, and GPU scene viewports. One C++17 runtime executes identical scripts natively on Metal and Vulkan and inside `caliper-views.wasm` on WebGPU. UI pieces follow [UI Principles](ui-principles.md) and share the manifest, content hash, and review gate of GPU pieces ([Graphics and Pieces](graphics-and-pieces.md)). Saved blueprints, C++ instruments over Instrument ABI, and native Caliper App chrome stay unchanged.

```mermaid
flowchart LR
    src["piece.toml and ui.luau"] --> check["Luau Strict Type Checker"]
    check --> comp["Luau Bytecode Compiler"]
    comp --> vm["Sandboxed Luau VM"]
    vm --> bind["ImGui, ImPlot, and Draw List"]
    bind --> app["Caliper App (Metal or Vulkan)"]
    bind --> web["Caliper JS (caliper-views.wasm)"]
    vm --> out["Outbound Command Buffer"]
    out --> queue["CommandQueue"]
```

## Piece Format

A UI piece places one optional script file, `ui.luau`, inside the piece folder beside `piece.toml`. Optional WGSL files (`common.wgsl`, `derive.wgsl`, and `draw.wgsl`) live in that same folder when the piece also runs GPU passes. In `piece.toml`, an optional `[ui]` table sets frame limits and interface metadata. Inline `[[piece]]` definitions inside a blueprint store the script under `files.ui` beside `files.common`, `files.derive`, and `files.draw`.

### Format Decision

Two designs can add scripted panels to blueprints. One design defines a separate UI piece kind with its own folder layout, manifest schema, command group, and review path. The chosen design places `ui.luau` as a fourth file inside the piece format ([Piece Format Reference](../reference/piece-format.md)).

Three architectural reasons favor `ui.luau` as a fourth piece file over a separate UI piece kind:

1. **Unified content hash, versions, and provenance review:** The fourth file enters `piece_hash` (`sha256:` over the canonical manifest, imports, and piece files) directly. UI pieces reuse `PieceRef` (`name`, `version`, `from`, `hash`), `provenance.reviewed` gates on foreign blueprints, and immutable folders under `<workspace>/pieces/<name>/<version>/`. All seven `piece.*` commands (`piece.check`, `piece.list`, `piece.show`, `piece.save`, `piece.copy`, `piece.update`, and `piece.remove`) handle UI pieces without duplicate commands or separate review paths.
2. **Composable GPU and UI pieces:** One versioned piece can carry `[ui]` alone for a pure control or chart panel. A piece can combine `[derive]` and `[ui]` so a GPU compute shader reduces live tensors into published `[[resources]]` for `ui.luau`. It can also combine `[derive]`, `[draw]`, and `[ui]` to pair a GPU scene viewport with a companion inspector panel. One content hash locks the resource struct layouts and the Luau reader together.
3. **Minimal blueprint and validator surface:** Blueprints add `primitive = "ui"` to `[[panel]]`, and a `[[program]]` entry targets it through `panel = "<panel_id>"`. That structure matches how `scene` panels attach `draw.wgsl` pieces. WGSL passes (`check_piece_source` and `resolve_imports` in `src/builder/programs/pieces.cpp`) skip `.luau` files, thus Luau `::` type assertions stay intact. The validator routes `ui.luau` directly to the Luau static checker and bytecode compiler.

### Manifest and Blueprint Integration

A pure UI piece declares its name, version, optional parameters, and `[ui]` table in `piece.toml`. A hybrid piece adds `[[inputs]]`, `[[resources]]`, `[derive]`, or `[draw]` in the same manifest. Each blueprint `[[panel]]` of primitive `ui` owns its layout rectangle. A `ui` panel accepts at most one `[ui]` program plus up to 16 `[draw]` programs, or one hybrid piece with both halves.

```toml
# piece.toml inside <workspace>/pieces/loss_inspector/1/
name = "loss_inspector"
version = 1
description = "Interactive loss chart and threshold control"

[[params]]
name = "smoothing"
type = "f32"
default = 0.25
min = 0.0
max = 0.99
title = "Smoothing"

[ui]
frame_ms = 4.0
```

```toml
# Blueprint panel and program binding
[[panel]]
id = "loss_ui"
title = "Loss Inspector"
primitive = "ui"
bind = { loss = "metrics:train/loss" }

[[program]]
id = "loss_inspector_1"
panel = "loss_ui"
piece = { name = "loss_inspector", version = 1, from = "workspace", hash = "sha256:..." }
params = { smoothing = { state = "ema_alpha", default = 0.25 } }
```

### Capture History

The diffusion capture calls the internal `caliper._programs.at_step(step, capture=True)` after it publishes each evaluation.
This option bypasses the program cadence to retain a resource version at each new step.
A repeated step does not duplicate its version, and program memory and time limits still apply.
Training uses the default adaptive cadence.

## Immediate-Mode Interface v1

Every `ui.luau` script executes inside a per-frame immediate-mode contract that mirrors Dear ImGui and ImPlot. The interface applies Sternbild visual tokens and panel clipping automatically. Scripts keep local module state across frames inside their sandboxed VM, and they read blueprint state, sources, and picks through read-only tables. All state changes across the panel boundary pass through typed session APIs or the command queue.

### Script Entry Contract

A `ui.luau` module returns a table with a typed `draw` function:

```luau
--!strict
return {
    draw = function(ctx: UiContext): ()
        local raw = state.get("ema_alpha")
        local alpha = if type(raw) == "number" then raw else (params.get("smoothing") or 0.25)
        ui.text_mono(string.format("step %d", ctx.step or 0))
        local next_alpha, changed = ui.slider("Smoothing", alpha, 0.0, 0.99)
        if changed then
            state.set("ema_alpha", next_alpha)
        end

        local series = sources.series("loss")
        if series and plot.begin("Loss", { height = 220 }) then
            plot.line("train", series.x, series.y)
            plot.finish()
        end

        if ui.button("Pause Run") then
            cmd.run("run.pause", { op = "pause" })
        end
    end,
}
```

Before each frame, the runtime opens a clipped, scrollable Dear ImGui child region sized to the panel content rectangle. It then pushes a unique `PushID` scope for that panel and program. Widget identifiers inside one UI piece never collide with widgets in adjacent panels or Caliper App chrome. After `draw(ctx)` returns, the runtime pops the ID scope, closes the child region, and drains outbound commands once panel draw finishes.

### Layout and Widgets

The `ui` module provides Dear ImGui layout helpers and controls styled through `sternbild::apply_style()` (`src/host/ui/sternbild_theme.h`). Callback helpers (`ui.row(fn)`, `ui.column(fn)`, `ui.group(fn)`, `ui.indent(w, fn)`, and `ui.scroll(id, w, h, fn)`) open and close Dear ImGui scopes automatically. Interactive widgets follow Dear ImGui conventions and return the updated value with a `changed` boolean.

Small tensors render inline through `ui.image(id, data, opts?)`, which accepts a `TensorData` table or a flat number array with dimensions. The function maps scalar values through a built-in colormap into RGBA8 pixels inside the per-frame pixel cap. It returns a read-only `ImageInput` table with hover, click, drag, modifier, and zero-based `tex_x` and `tex_y` texel coordinates.

Labeled `ui.slider`, `ui.slider_int`, and `ui.range` controls align across stacked rows in the C++ binding. When a label does not start with `##`, the binding draws one left label column in `theme.secondary` and an aligned track. It places the formatted monospace readout in `theme.text` at a fixed right column outside the track handle. Long labels truncate cleanly with an ellipsis and show the full label in a hover tooltip. Controls with `##` labels keep bare tracks for custom layouts. The `ui.field_row(label, value_text?, fn)` helper wraps custom controls inside those exact label, control, and value columns.

| Module | Function Signature | Behavior |
|---|---|---|
| `ui` (Layout) | `ui.row(fn)` | Places child calls inside a horizontal flow group |
| `ui` (Layout) | `ui.same_line(offset?, spacing?)` | Places the next item on the current line with optional offset and gap |
| `ui` (Layout) | `ui.column(fn)` | Groups child calls inside a vertical block |
| `ui` (Layout) | `ui.group(fn)` | Wraps child calls in an `ImGui::BeginGroup` / `EndGroup` block |
| `ui` (Layout) | `ui.field_row(label, value_text?, fn)` | Aligns a custom control inside one left label column, control track, and optional right monospace value column |
| `ui` (Layout) | `ui.separator()` | Draws a 1 px horizontal Sternbild rule across the content width |
| `ui` (Layout) | `ui.spacing()` | Adds vertical item spacing |
| `ui` (Layout) | `ui.dummy(w, h)` | Reserves an empty layout box of width `w` and height `h` |
| `ui` (Layout) | `ui.indent(w, fn)` | Indents child calls by `w` logical pixels and restores indent on return |
| `ui` (Layout) | `ui.scroll(id, w, h, fn)` | Opens a clipped scrollable child region with scoped ID `id` |
| `ui` (Layout) | `ui.area(id, x, y, w, h, opts?, fn)` | Places a clipped child region by panel fractions with optional z-order and style |
| `ui` (Layout) | `ui.begin_table(id, cols, flags?) -> boolean` | Starts a Sternbild booktabs table with `cols` columns |
| `ui` (Layout) | `ui.table_setup_column(label, width?)` | Configures a column header and optional width inside an open table |
| `ui` (Layout) | `ui.table_headers_row()` | Draws the header row for configured table columns |
| `ui` (Layout) | `ui.table_next_row()` | Advances to the next row inside an open table |
| `ui` (Layout) | `ui.table_next_column() -> boolean` | Advances to the next column inside an open table |
| `ui` (Layout) | `ui.end_table()` | Closes an open table |
| `ui` (Layout) | `ui.tabs(id, items, current?) -> (number, boolean)` | Draws a tab strip from `items` and returns `(1_based_index, changed)` |
| `ui` (Layout) | `ui.begin_tab_bar(id) -> boolean` | Opens a tab bar container with scoped ID `id` |
| `ui` (Layout) | `ui.begin_tab_item(label) -> boolean` | Opens a tab item and returns `true` when selected |
| `ui` (Layout) | `ui.end_tab_item()` | Closes an active tab item |
| `ui` (Layout) | `ui.end_tab_bar()` | Closes an open tab bar |
| `ui` (Layout) | `ui.collapsing_header(label, default_open?) -> boolean` | Draws a collapsible section header and returns its open state |
| `ui` (Layout) | `ui.avail_size() -> (number, number)` | Returns available content width and height in logical pixels |
| `ui` (Widgets) | `ui.text(text)` | Draws primary parchment text in the UI font |
| `ui` (Widgets) | `ui.text_muted(text)` | Draws secondary muted text for metadata and labels |
| `ui` (Widgets) | `ui.text_mono(text)` | Draws tabular monospace text in the mono font |
| `ui` (Widgets) | `ui.button(label, w?, h?) -> boolean` | Draws a square button and returns `true` on click |
| `ui` (Widgets) | `ui.small_button(label) -> boolean` | Draws a compact inline button and returns `true` on click |
| `ui` (Widgets) | `ui.checkbox(label, value) -> (boolean, boolean)` | Draws a checkbox and returns `(next_value, changed)` |
| `ui` (Widgets) | `ui.toggle(label, value) -> (boolean, boolean)` | Draws a two-state toggle switch and returns `(next_value, changed)` |
| `ui` (Widgets) | `ui.slider(label, value, min, max, opts?) -> (number, boolean)` | Draws an aligned float slider field row (or bare track for `##` labels) and returns `(next_value, changed)` |
| `ui` (Widgets) | `ui.slider_int(label, value, min, max) -> (number, boolean)` | Draws an aligned integer slider field row (or bare track for `##` labels) and returns `(next_value, changed)` |
| `ui` (Widgets) | `ui.range(label, lo, hi, min, max, opts?) -> (number, number, boolean)` | Draws an aligned dual-handle range field row (or bare track for `##` labels) and returns `(lo, hi, changed)` |
| `ui` (Widgets) | `ui.input_text(label, value, opts?) -> (string, boolean)` | Draws a bounded text input and returns `(next_text, changed)` |
| `ui` (Widgets) | `ui.combo(label, current, items) -> (number, boolean)` | Draws a dropdown selector and returns `(1_based_index, changed)` |
| `ui` (Widgets) | `ui.segmented(label, current, items) -> (number, boolean)` | Draws a segmented button strip and returns `(1_based_index, changed)` |
| `ui` (Widgets) | `ui.selectable(label, selected) -> boolean` | Draws a selectable row item and returns `true` on click |
| `ui` (Widgets) | `ui.progress_bar(fraction, label?)` | Draws a progress bar from `0.0` to `1.0` with optional overlay text |
| `ui` (Widgets) | `ui.tooltip(text)` | Shows a hover tooltip attached to the previous item |
| `ui` (Widgets) | `ui.image(id, data, opts?) -> ImageInput` | Draws a colormapped 2-D tensor or array image and returns read-only pointer and texel input |

### ImPlot Charts and 2-D Vector Surface

The `plot` module wraps ImPlot directly and applies Sternbild color tokens and the Sternbild UI font automatically. On `plot.begin`, the backend pushes `ground`, `rule_faint`, `rule`, `secondary`, `plate`, `text`, a Sternbild series colormap from `line`, and `ui_font` at `ui_size`. `plot.finish` and `UiCheckpoint` pop those colors, style values, colormap, and font stacks cleanly.

A script calls `plot.begin(title, opts?)`, emits series calls only when it returns `true`, and closes the plot with `plot.finish()`. Point arrays pass as Luau number arrays or typed buffers under the per-frame cap on plot points. `plot.heatmap` draws a 2-D `TensorData` matrix or flat array with row `0` at the top (`y_max`) and the last row at `y_min`. Over `[0, cols]` by `[0, rows]`, plot coordinate `(px, py)` maps to `col = floor(px)` and `row = rows - 1 - floor(py)`.

Interactive plot queries and tools let scripts inspect and edit coordinates inside an open plot. `plot.clicked(button?)` and `plot.double_clicked(button?)` return click status with plot coordinates, and `plot.limits()` returns the visible axis bounds. `plot.drag_line_x`, `plot.drag_line_y`, `plot.drag_point`, and `plot.drag_rect` expose ImPlot drag handles that return updated coordinates and a `changed` boolean. Scripts convert between data and screen space with `plot.plot_to_pixels` and `plot.pixels_to_plot`. The `plot.draw_*` functions stay available as aliases that paint clipped marks in screen pixels.

The `canvas` module provides a 2-D vector surface on the GPU over Dear ImGui `ImDrawList` (`caliper_ui::VectorSurface`). A script opens a standalone surface with `canvas.begin(id, w, h)` to get local `(0, 0)` to `(w, h)` pixel coordinates. Inside `plot.begin`..`plot.finish` and `scene.begin`..`scene.finish`, Caliper binds an active `VectorSurface` automatically without a `canvas.begin` call. In all three scopes, scripts call the full `canvas` vector, path, curve, transform, text, image, pointer, and hit-test API. Shapes with an `id` option enter analytical hit tests in painter order through `canvas.hit()`, `canvas.finish()`, and next-frame `CanvasInput.hit`. Scripts that need legacy screen-origin coordinates call `canvas.reserve(id, w, h)` to receive `(CanvasRect, CanvasInput)`, and every surface shares `canvas.input()` and `canvas.local_pointer()`.

Each `CanvasInput` and `CanvasLocalPointer` table stays frozen and read-only, thus scripts update application state only through `state.set`, `picks.select`, `cursor.*`, or `cmd.run`. Every `canvas.*` call clips to the intersection of the active surface box and the panel content rectangle. Inside `plot.begin`, the surface clips to the inner plot rectangle, and `plot.finish()` flushes it and caches the hit ID. Inside `scene.begin`, the surface draws on the clipped overlay channel above the GPU texture, and `scene.finish()` flushes it. While hovered, a standalone canvas claims wheel keys through `SetItemKeyOwner`, thus wheel input targets the canvas instead of an outer `ui.scroll` region. In Caliper Web, `web_input.cpp` pairs `setPointerCapture` with `window` fallback listeners, and drags that cross the `<canvas>` boundary end cleanly.

Draw, transform, path, space, and query calls on `canvas` require an open `canvas.begin`, `canvas.reserve`, `plot.begin`, or `scene.begin` scope. `canvas.text_size` works outside any scope, and `canvas.finish` returns `nil` when no standalone canvas is open. Calls to `canvas.begin`, `canvas.reserve`, or `canvas.finish` inside `plot.begin` or `scene.begin` raise `program.ui_error`. A non-tooltip `ui.*` or `plot.begin` call inside `canvas.begin` also raises `program.ui_error`. An unknown option key, an invalid `rule`, `join`, `cap`, or `space` string, or an out-of-range float argument raises `program.ui_error`.

#### Unified Coordinate Spaces

The `CoordSpace` type selects how `canvas.*` coordinates map into surface-local pixels: `"pixels"`, `"plot"`, or `"world"`. Every scope starts in `"pixels"`, where `(0, 0)` is the top-left corner of the standalone canvas, inner plot rectangle, or scene viewport. A script changes the active space with `canvas.set_space(space)`, reads it with `canvas.get_space()`, or applies a temporary space with `canvas.with_space(space, fn)`. `canvas.with_space` restores the previous space on normal return and error unwind, and `plot.finish()` or `scene.finish()` resets the space to `"pixels"`.

Scripts can also override the active space per call through `space` and optional `z` (default `0.0`) on `FillOpts`, `StrokeOpts`, `CanvasTextOpts`, and `ImageOpts`. In `"plot"` space, valid only inside `plot.begin`, coordinates map through `ImPlot::PlotToPixels` into plot-local pixels. In `"world"` space, valid only inside `scene.begin`, coordinates map through `scene.world_to_pixels` into viewport-local pixels. Path builders (`move_to`, `line_to`, `quad_to`, `cubic_to`, and `arc`) accept optional `z` arguments, and `polygon` and `polyline` accept `{ x, y, z }` vertices. For `circle`, `circle_filled`, `ellipse`, and `ellipse_filled` in `"plot"` or `"world"` space, radii scale in data or world units when `screen_space` is not `true`. A call with `"plot"` outside `plot.begin` or `"world"` outside `scene.begin` raises `program.ui_error`.

| Module | Function Signature | Behavior |
|---|---|---|
| `plot` | `plot.begin(title, opts?) -> boolean` | Opens an ImPlot frame with optional size, axis labels, and flags |
| `plot` | `plot.line(label, xs_or_ys, ys?, style?)` | Plots a 1-D or 2-D line series with Sternbild `ImPlotSpec` defaults |
| `plot` | `plot.scatter(label, xs_or_source, ys_or_style?, style?)` | Plots scatter markers from paired arrays or a bound source slot with optional mark keys |
| `plot` | `plot.bars(label, xs_or_values_or_source, ys_or_style?, style?)` | Plots vertical or horizontal bars from arrays or a bound source slot with optional mark keys |
| `plot` | `plot.shaded(label, xs, y1, y2?, style?)` | Fills the shaded band between `y1` and `y2` (or a reference line) |
| `plot` | `plot.vline(label, xs, style?)` | Draws vertical reference lines at `xs` |
| `plot` | `plot.hline(label, ys, style?)` | Draws horizontal reference lines at `ys` |
| `plot` | `plot.heatmap(label, data, opts?)` | Draws a colormapped 2-D matrix from a tensor or array with row `0` at `y_max` |
| `plot` | `plot.hovered() -> boolean` | Returns `true` when the pointer hovers over the active plot area |
| `plot` | `plot.mouse_pos() -> (number, number)` | Returns pointer coordinates in active plot axis units |
| `plot` | `plot.clicked(button?) -> (boolean, number, number)` | Returns click state and plot coordinates for the given mouse button |
| `plot` | `plot.double_clicked(button?) -> (boolean, number, number)` | Returns double-click state and plot coordinates for the given mouse button |
| `plot` | `plot.drag_line_x(id, x, opts?) -> (number, boolean)` | Draws a vertical drag guide and returns `(next_x, changed)` |
| `plot` | `plot.drag_line_y(id, y, opts?) -> (number, boolean)` | Draws a horizontal drag guide and returns `(next_y, changed)` |
| `plot` | `plot.drag_point(id, x, y, opts?) -> (number, number, boolean)` | Draws a 2-D drag handle and returns `(next_x, next_y, changed)` |
| `plot` | `plot.drag_rect(id, x1, y1, x2, y2, opts?) -> (number, number, number, number, boolean)` | Draws a resizable plot rectangle and returns `(x1, y1, x2, y2, changed)` |
| `plot` | `plot.plot_to_pixels(x, y) -> (number, number)` | Converts plot axis coordinates to screen pixel coordinates |
| `plot` | `plot.pixels_to_plot(px, py) -> (number, number)` | Converts screen pixel coordinates to plot axis coordinates |
| `plot` | `plot.limits() -> PlotLimits` | Returns visible plot axis bounds (`x_min`, `x_max`, `y_min`, `y_max`) |
| `plot` | `plot.draw_line(x1, y1, x2, y2, color, thickness?)` | Alias that draws a line segment on the clipped plot draw list in screen pixels |
| `plot` | `plot.draw_rect(x, y, w, h, color, thickness?)` | Alias that draws a rectangle outline on the clipped plot draw list in screen pixels |
| `plot` | `plot.draw_rect_filled(x, y, w, h, color)` | Alias that draws a filled rectangle on the clipped plot draw list in screen pixels |
| `plot` | `plot.draw_circle(cx, cy, r, color, thickness?)` | Alias that draws a circle outline on the clipped plot draw list in screen pixels |
| `plot` | `plot.draw_circle_filled(cx, cy, r, color)` | Alias that draws a filled circle on the clipped plot draw list in screen pixels |
| `plot` | `plot.draw_text(x, y, text, color, mono?)` | Alias that draws UI or monospace text on the clipped plot draw list in screen pixels |
| `plot` | `plot.finish()` | Flushes the plot vector surface, caches its hit `id`, and closes the ImPlot frame |
| `canvas` | `canvas.begin(id, w, h) -> CanvasInput` | Reserves a clipped 2-D vector surface with local `(0, 0)` origin and returns read-only pointer input |
| `canvas` | `canvas.finish() -> string?` | Flushes the standalone vector surface, caches the final hit `id`, and returns the topmost hit `id` |
| `canvas` | `canvas.hit() -> string?` | Returns the live topmost hit `id` among shapes drawn so far on the active surface |
| `canvas` | `canvas.reserve(id, w, h) -> (CanvasRect, CanvasInput)` | Reserves a legacy screen-origin clipped 2-D box and returns its bounds and read-only pointer input |
| `canvas` | `canvas.input() -> CanvasInput` | Returns the read-only `CanvasInput` snapshot of the active `canvas`, `plot`, or `scene` surface |
| `canvas` | `canvas.local_pointer() -> CanvasLocalPointer` | Returns pointer press, drag, and release coordinates in the current transform space |
| `canvas` | `canvas.set_space(space)` | Sets the active `CoordSpace` (`"pixels"`, `"plot"`, or `"world"`) for subsequent draw calls |
| `canvas` | `canvas.get_space() -> CoordSpace` | Returns the active `CoordSpace` of the current surface |
| `canvas` | `canvas.with_space(space, fn)` | Runs `fn` under `space` and restores the previous `CoordSpace` on exit or error |
| `canvas` | `canvas.push_transform()` | Saves the current 2-D affine transform onto the transform stack (at most 64 deep) |
| `canvas` | `canvas.pop_transform()` | Restores the previous 2-D affine transform from the transform stack |
| `canvas` | `canvas.reset_transform()` | Resets the current transform to the root canvas origin and keeps stack depth unchanged |
| `canvas` | `canvas.translate(dx, dy)` | Post-multiplies the active transform by a local translation |
| `canvas` | `canvas.rotate(radians)` | Post-multiplies the active transform by a rotation in radians |
| `canvas` | `canvas.scale(sx, sy?)` | Post-multiplies the active transform by non-uniform or uniform scale factors (`sy = sx` when omitted) |
| `canvas` | `canvas.to_local(sx, sy) -> (number, number)` | Maps screen pixel coordinates through the inverse of the current transform |
| `canvas` | `canvas.to_screen(lx, ly) -> (number, number)` | Maps local coordinates through the current transform into screen pixel coordinates |
| `canvas` | `canvas.begin_path()` | Clears the active vector path builder |
| `canvas` | `canvas.move_to(x, y, z?)` | Starts a new subpath at `(x, y, z?)` in the active space (at most 256 subpaths) |
| `canvas` | `canvas.line_to(x, y, z?)` | Appends a straight segment to `(x, y, z?)` in the active space |
| `canvas` | `canvas.quad_to(cx, cy, x, y, cz?, z?)` | Appends an adaptively flattened quadratic Bezier curve with optional `"world"` depth values |
| `canvas` | `canvas.cubic_to(c1x, c1y, c2x, c2y, x, y, c1z?, c2z?, z?)` | Appends an adaptively flattened cubic Bezier curve with optional `"world"` depth values |
| `canvas` | `canvas.arc(cx, cy, r, a0, a1, ccw?, z?)` | Appends a circular arc from angle `a0` to `a1` in radians with optional `"world"` depth |
| `canvas` | `canvas.close_path()` | Marks the current subpath closed for fill and closed-stroke joins |
| `canvas` | `canvas.fill(color, opts?)` | Triangulates and fills the current path with `nonzero` or `evenodd` winding and optional `id` or `space` |
| `canvas` | `canvas.stroke(color, thickness?, opts?)` | Strokes the current path with configurable `join`, `cap`, `miter_limit`, `screen_space`, `space`, and `id` |
| `canvas` | `canvas.polygon(points, color, opts?)` | Fills a simple or concave polygon from `{ { x, y } }`, `{ { x, y, z } }`, or flat numbers |
| `canvas` | `canvas.polyline(points, color, closed?, thickness?, opts?)` | Strokes an open or closed polyline from 2-D, 3-D, or flat points with optional `StrokeOpts` |
| `canvas` | `canvas.line(x1, y1, x2, y2, color, thickness?, opts?)` | Draws an anti-aliased line segment with optional `StrokeOpts` |
| `canvas` | `canvas.bezier_cubic(x0, y0, c1x, c1y, c2x, c2y, x3, y3, color, thickness?, opts?)` | Strokes a cubic Bezier curve with optional `StrokeOpts` |
| `canvas` | `canvas.bezier_quad(x0, y0, cx, cy, x2, y2, color, thickness?, opts?)` | Strokes a quadratic Bezier curve with optional `StrokeOpts` |
| `canvas` | `canvas.rect(x, y, w, h, color, thickness?, opts?)` | Draws a square-cornered rectangle outline with optional `StrokeOpts` |
| `canvas` | `canvas.rect_filled(x, y, w, h, color, opts?)` | Draws a filled square-cornered rectangle with optional `FillOpts` |
| `canvas` | `canvas.rounded_rect(x, y, w, h, r, color, thickness?, opts?)` | Draws a rounded rectangle outline with corner radius `r` |
| `canvas` | `canvas.rounded_rect_filled(x, y, w, h, r, color, opts?)` | Draws a filled rounded rectangle with corner radius `r` |
| `canvas` | `canvas.circle(cx, cy, r, color, thickness?, opts?)` | Draws a circle outline with optional `StrokeOpts` |
| `canvas` | `canvas.circle_filled(cx, cy, r, color, opts?)` | Draws a filled circle with optional `FillOpts` |
| `canvas` | `canvas.ellipse(cx, cy, rx, ry, color, thickness?, opts?)` | Draws an ellipse outline with semi-axes `rx` and `ry` |
| `canvas` | `canvas.ellipse_filled(cx, cy, rx, ry, color, opts?)` | Draws a filled ellipse with semi-axes `rx` and `ry` |
| `canvas` | `canvas.text(x, y, text, color, mono_or_opts?)` | Draws transformed, aligned text in the Sternbild UI or monospace font |
| `canvas` | `canvas.text_size(text, mono_or_opts?) -> (number, number)` | Measures local text width and height for the selected font and size |
| `canvas` | `canvas.image(x, y, w, h, data, opts?)` | Draws a colormapped 2-D tensor or array image inside the clipped box under the active transform |
| `canvas` | `canvas.drag(id, x, y, opts?) -> (number, number, DragState)` | Runs a host-owned drag on handle `id` with optional axis, path, snap, clamp, and `Escape` cancel |
| `canvas` | `canvas.brush(id, opts?) -> ({ MarkKey }, RegionGestureState)` | Runs a host-owned rectangular brush over registered marks and returns enclosed keys on the same frame |
| `canvas` | `canvas.lasso(id, opts?) -> ({ MarkKey }, RegionGestureState)` | Runs a host-owned freehand polygon lasso over registered marks and returns enclosed keys on the same frame |
| `canvas` | `canvas.mark(key, x, y, opts?)` | Registers a mark center `(x, y)` under `key` in the active surface for same-frame brush and lasso tests |

| `canvas` | `canvas.mark(x, y, w, h, opts) -> boolean` | Registers an invisible keyed hit rectangle with automatic Sternbild highlight and returns current hit status |

#### Vector Canvas Pattern

This `--!strict` script combines `canvas.begin`, nested transforms, hit-tested Bezier curves, host-owned `canvas.drag`, and `cmd.run("run.eval", ...)`.

```luau
--!strict
local handle_x = 120.0
local handle_y = 60.0

return {
    draw = function(_ctx: UiContext): ()
        canvas.begin("curve_probe", 320, 180)
        canvas.rect_filled(0, 0, 320, 180, theme.deep)

        canvas.push_transform()
        canvas.translate(20, 20)
        canvas.scale(1.5, 1.5)

        local drag: DragState
        handle_x, handle_y, drag = canvas.drag("ctrl", handle_x, handle_y, {
            min_x = 10,
            max_x = 180,
            min_y = 10,
            max_y = 90,
            radius = 12,
        })
        if drag.released then
            cmd.run("run.eval", { shape = { 1, 2 }, values = { handle_x / 180.0, handle_y / 90.0 } })
        end

        canvas.begin_path()
        canvas.move_to(10, 80)
        canvas.cubic_to(handle_x, handle_y, 140, 20, 180, 80)
        canvas.stroke(theme.accent, 3.0, { cap = "round", join = "round", id = "curve" })
        local col: number = if drag.active then theme.accent else theme.warning
        canvas.circle_filled(handle_x, handle_y, 7.0, col, { id = "ctrl", hit_padding = 4 })
        canvas.pop_transform()

        local hit_id = canvas.finish()
        ui.text_mono(string.format("hit=%s handle=(%.0f, %.0f)", hit_id or "none", handle_x, handle_y))
    end,
}
```

### Native Source Plots

Source plots keep large arrays in native memory. `plot.line(label, slot, style)` reads the paired coordinates of a series source directly. Use a `PlotSpec` variable for the style argument. Source lines and scatter plots share the plot point guard with array plots. The measured guard permits all 64 series lines at 8,192 points each. Source table rows use the table row guard.

`sources.series_bounds(slot, x_log?, y_log?)` returns the paired row count and finite bounds for each axis. A logarithmic axis excludes values at or below zero. The result has `count`, `x_min`, `x_max`, `y_min`, and `y_max` fields. An axis without valid values has no bounds. `sources.series_nearest(slot, x)` returns the coordinates of the nearest finite sample, or two nil values for an empty source.

`plot.scatter3d(label, slot, opts)` draws a complete ImPlot3D plot through the Caliper renderer. It needs no GPU scene provider. Native and WebAssembly hosts use the same normalized box, orthographic projection, and square markers. Each axis has independent data limits, and `fit = true` resets these limits after a data change. The plot retains its rotation across refits.

The options include `width`, `height`, `x_label`, `y_label`, `z_label`, and `fit`. The `x`, `y`, `z`, `color_col`, and `size_col` fields select source columns by name or one-based index. The `color` field supplies a uniform packed RGBA value. The `size` field supplies the marker diameter in pixels before the square-marker factor of `1 / sqrt(2)`. A size column multiplies this value for each point.

Source scatter calls with `PlotSpec` retain linked picks. Stock panels use native square markers through `color_col`, `size_col`, and `size`. Both paths use the shared point guard. Source lines also register their explicit keys for brush and lasso selection.

### GPU Scene Views

The `scene` module embeds GPU viewports inside a `ui` panel in Caliper App and Caliper Web. A script opens a viewport with `scene.begin(id, w, h, opts?)`, draws content when it returns `true`, and closes it with `scene.finish()`. Width or height values at or below `0` fill the available panel space, with a minimum of `1` logical pixel. One viewport renders Luau GPU batches, `[draw]` programs on that `ui` panel, or an external scene panel. In Caliper App, `state.set` and `cursor.*` update embedded `[draw]` shaders on the same frame, while Caliper Web applies `cursor.*` on the next frame.

Inside an open viewport, `scene.points(id, opts)` renders GPU point clouds through `points@1`, and `scene.lines(id, opts)` renders segments or strips through `lines@1`. Both calls cache a digest per `id` and skip GPU uploads when positions, colors, radii, and options stay unchanged. When a later frame omits a previous `id`, `scene.finish()` removes that batch automatically. Pass `opts.program` to draw one `[draw]` program, or omit it to draw all `[draw]` programs on that panel. Pass `opts.panel` to borrow a scene panel outside `[layout]`, or pass `opts.live_scene` for a live scene. Both `opts.panel` and `opts.live_scene` require a live Caliper App window and render placeholders in Caliper Web and single-panel `panel.render`.

By default, a viewport uses a 2-D `pan_zoom` camera with Cartesian `y_down = false`, center `(0, 0)`, and `half_height = 1.25`. Set `opts.camera = "orbit"` for 3-D orbit, or set `opts.lock_view = true` to lock the initial camera. When `opts.interactive` is `true` (the default), pointer drags and wheel motion move the viewport camera. Host gestures (`canvas.drag`, `canvas.brush`, and `canvas.lasso`) suppress left-drag camera motion automatically, while `opts.interactive = false` locks camera input for raw `scene.input()` loops.

`SceneInput.x`, `SceneInput.y`, `scene.world_to_pixels`, `scene.pixels_to_world`, and `scene.draw_*` all use viewport-local logical pixels (`0..w`, `0..h`), while `scene.rect()` returns panel placement. `scene.begin` also binds an active `VectorSurface` on the clipped overlay channel above the GPU texture. Scripts thus call `canvas.*` in `"pixels"` or `"world"` space and read `canvas.hit()`, while `scene.draw_*` stays as a viewport-local alias.

Both `scene.input()` and `scene.finish()` return a frozen `SceneInput` table with pointer state, mouse buttons, modifiers, `pick`, and `hover_pick`. When a click resolves on the GPU, `inp.pick` holds a `PickData` table for one frame (`if inp.pick then`), then returns to `nil`. A `scene.points` or `scene.lines` hit sets `entity` to `id`, zero-based `index` and `row_id`, and hit coordinates `x`, `y`, and `z`. A hit on a `[draw]` program sets `program`, zero-based `item` and `index`, `step`, and decoded `fields`. While the pointer stays over the viewport, 30 Hz GPU queries update `inp.hover_pick` and clear it to `nil` on miss or exit. Nested `scene.begin` calls, `ui.begin_table` inside `scene.begin`, calls inside `plot.begin`, or stray `scene.*` calls raise `program.ui_error`, and `UiCheckpoint` unwinds open viewports.

| Module | Function Signature | Behavior |
|---|---|---|
| `scene` | `scene.begin(id, w, h, opts?) -> boolean` | Opens a GPU scene viewport with optional camera, source, and interaction options |
| `scene` | `scene.points(id, opts)` | Submits a GPU point cloud through `points@1` |
| `scene` | `scene.lines(id, opts)` | Submits a GPU segment or strip batch through `lines@1` |
| `scene` | `scene.rect() -> CanvasRect` | Returns the panel screen rectangle (`x`, `y`, `w`, `h`) of the open viewport |
| `scene` | `scene.input() -> SceneInput` | Returns the frozen pointer (`0..w`, `0..h`) and GPU pick snapshot of the open viewport |
| `scene` | `scene.world_to_pixels(x, y, z?) -> (number, number)` | Projects world coordinates into viewport-local logical pixels (`0..w`, `0..h`) |
| `scene` | `scene.pixels_to_world(px, py, z?) -> (number, number, number)` | Unprojects viewport-local logical pixels (`0..w`, `0..h`) onto world plane `z` (default `0`) |
| `scene` | `scene.draw_line(x1, y1, x2, y2, color, thickness?)` | Alias that draws a clipped 2-D line above the GPU texture in viewport-local pixels |
| `scene` | `scene.draw_rect(x, y, w, h, color, thickness?)` | Alias that draws a clipped rectangle outline above the GPU texture in viewport-local pixels |
| `scene` | `scene.draw_rect_filled(x, y, w, h, color)` | Alias that draws a clipped filled rectangle above the GPU texture in viewport-local pixels |
| `scene` | `scene.draw_circle(cx, cy, r, color, thickness?)` | Alias that draws a clipped circle outline above the GPU texture in viewport-local pixels |
| `scene` | `scene.draw_circle_filled(cx, cy, r, color)` | Alias that draws a clipped filled circle above the GPU texture in viewport-local pixels |
| `scene` | `scene.draw_text(x, y, text, color, mono?)` | Alias that draws clipped UI or monospace text above the GPU texture in viewport-local pixels |
| `scene` | `scene.finish() -> SceneInput` | Flushes the overlay vector surface, renders the GPU texture beneath overlays, and returns frozen `SceneInput` |

```luau
--!strict
local handle_x = 0.5
local handle_y = 0.5

return {
    draw = function(_ctx: UiContext): ()
        if scene.begin("view", 0, 320, { half_height = 1.5 }) then
            scene.points("cloud", { xs = { -0.5, 0.0, 0.5 }, ys = { -0.2, 0.4, 0.1 }, size = 6 })
            local drag: DragState
            handle_x, handle_y, drag = canvas.drag("handle", handle_x, handle_y, {
                space = "world",
                z = 0,
                radius = 10,
            })
            local col: number = if drag.active then theme.warning else theme.accent
            canvas.circle_filled(handle_x, handle_y, 6, col, {
                space = "world",
                z = 0,
                screen_space = true,
                id = "handle",
            })
            local inp = scene.finish()
            if inp.pick and inp.pick.index ~= nil then
                picks.select({ entity = inp.pick.entity, index = inp.pick.index })
            end
        end
    end,
}
```

### Free Fractional Layout

`ui.area(id, x, y, w, h, opts?, fn)` places a child region by fractions of the active panel or parent area. The runtime maps `x`, `y`, `w`, and `h` to pixel bounds and clamps each extent to at least `1` pixel. The callback runs synchronously in a clipped child window of Dear ImGui, thus local variables and `state.set` calls update in the same frame. Before the child window opens, the backend saves the parent cursor state, and after the window closes, it restores that state. As a result, a `(0, 0, 1, 1)` area adds no scrollbars to the parent panel.

Inside `fn`, `ui.avail_size()` reports the inner area dimensions after padding, and nested `ui.area` calls use the parent area as their coordinate box. The optional `AreaOpts` table sets draw order, background fill, border stroke, inner padding, scroll mode, and pointer input. At the end of the panel draw, the runtime sorts sibling areas by `(order, sequence)` and writes `BeginOrderWithinParent` on each child window. Both draw submission and pointer hit tests then follow `order`, with later calls placed above earlier calls on equal `order`. When `interactive` is `false`, the runtime passes `ImGuiWindowFlags_NoInputs`, thus pointer events pass through the area to lower regions.

An area can hold widgets, a `canvas`, a `plot`, or a GPU `scene`, thus a `scene` or `plot` can sit over a `canvas`. Because every child window draws above the base panel, two stacked surfaces both sit inside `ui.area` blocks with explicit `order` values. The runtime rejects `ui.area` inside an open `canvas.begin`, `plot.begin`, or `scene.begin` scope with `program.ui_error`. The runtime also rejects unclosed `canvas`, `plot`, `scene`, table, or tab scopes on exit and caps area depth at `32` levels (`piece_ui_area_depth_max`). Each area pushes its own text region, thus layout checks verify text overlap inside each region without false alerts across layers.

| Option | Type | Default | Behavior |
|---|---|---|---|
| `order` | `number?` | `0` | Sets sibling draw order and pointer hit priority (higher values sit in front) |
| `bg` | `number?` | `nil` | Fills the area rectangle with a packed `RGBA8` color before `fn` runs |
| `border` | `boolean?` | `false` | Draws a 1 px border in Sternbild `rule` color around the area bounds |
| `padding` | `number?` | `0` | Applies uniform inner padding to the child window in logical pixels |
| `scroll` | `boolean?` | `false` | Enables scrollbars and wheel scroll inside the area when `true` |
| `interactive` | `boolean?` | `true` | Passes pointer and keyboard input through to lower areas when `false` |

```luau
--!strict
return {
    draw = function(_ctx: UiContext): ()
        ui.area("bg", 0, 0, 1, 1, { order = 0 }, function()
            local aw, ah = ui.avail_size()
            canvas.begin("stage", aw, ah)
            canvas.rect_filled(0, 0, aw, ah, theme.deep)
            canvas.finish()
        end)
        ui.area("inset_scene", 0.56, 0.04, 0.41, 0.46, {
            order = 10,
            bg = theme.with_alpha(theme.plate, 235),
            border = true,
            padding = 8,
        }, function()
            local sw, sh = ui.avail_size()
            if scene.begin("mini", sw, sh, { camera = "orbit" }) then
                scene.points("pts", { xs = { -0.4, 0.4 }, ys = { -0.2, 0.3 }, zs = { 0.0, 0.2 }, size = 6 })
                scene.finish()
            end
        end)
    end,
}
```

### Source-Bound Views

Caliper Web receives raw tensor bytes separately from the bounded Luau arrays.
Each raw tensor can contain up to 24 MiB before base64 encoding.
This size follows the browser decoder limit of 32 MiB per encoded source.
A tensor with 1,000,000 rows and three `f32` columns uses 12,000,000 bytes.

Large tensors and point clouds move straight from host storage to the GPU and never enter the Luau heap. A script passes a slot name instead of a Luau array to `ui.image`, `canvas.image`, `plot.heatmap`, `scene.points`, or `scene.lines`. `UiFrameInput` exposes a `source_resolver` callback in C++ that reads `PanelData` tensors, tabular slots, and `StepHistory` resources without copy into Luau. The source-view gallery checks a `1024x1024` activation map and a `1,000,000`-point cloud with VM heap below `2 MiB`. An optional benchmark compares their frame times with the 60 Hz display period.

For `scene.points` and `scene.lines`, set `opts.source` to a bound slot and omit `xs` and `ys`. Select columns by 1-based index or name through `x`, `y`, `z`, `color_col`, and `size_col` (`ColumnRef`). When a script omits `x` or `y`, `UiSceneHost` uses column `"x"` or `"y"`, or defaults to columns `1` and `2`. Pass `colormap`, `vmin`, and `vmax` to run any of the 16 built-in colormaps on the GPU. `UiSceneHost` keys the batch cache by source metadata in O(1) time and skips copies on unchanged frames. On a hit, `PickData` sets `entity` and `space` to the source ID and sets `index` and `row` to the zero-based row.

For `ui.image`, `canvas.image`, and `plot.heatmap`, pass a source slot string as the data argument. `UiSceneHost` caches a storage buffer of `f32` values per source version and runs `cs_colormap_texture` into a cached `RGBA8Unorm` texture. When `min`, `max`, or `colormap` changes, the GPU re-runs the colormap pass with zero CPU upload. When a cell covers at least one physical pixel, the draw list enables `DrawCallback_SetSamplerNearest` for sharp texel edges. In headless CPU tests with no GPU backend, `UiPanelHost` falls back to a cached `ImTextureData` upload.

Every source-bound image mark derives its pick key from the zero-based texel index (`tex_y * width + tex_x`). `ImageInput` returns `tex_x`, `tex_y`, `index`, `space`, `hover_pick`, and `pick` on hover or click. Source-bound `canvas.image` and `plot.heatmap` marks also emit frame hover picks and, unless `selectable` is `false`, click picks. `analyze_ui_piece` records every slot argument in `UiPieceAnalysis::sources_read`, thus `blueprint.check` tracks panel dependencies across links.

| Function | Source-Bound Signature | GPU Path and Pick Key |
|---|---|---|
| `ui.image` | `ui.image(id, source, opts?) -> ImageInput` | Cached `cs_colormap_texture` or RGB/RGBA texture, with `index = tex_y * width + tex_x` and `space = source_id` |
| `canvas.image` | `canvas.image(x, y, w, h, source, opts?)` | Cached GPU texture inside vector canvas with nearest sampler and texel hover and click picks |
| `plot.heatmap` | `plot.heatmap(label, source, opts?)` | Cached GPU texture through `ImPlot::PlotImage` with live-zoom nearest sampler and texel hover and click picks |
| `scene.points` | `scene.points(id, { source, x?, y?, z?, color_col?, size_col?, colormap?, vmin?, vmax?, size? })` | O(1) cached `points@1` batch up to `4,194,304` points, with `index = row` and `space = source_id` |
| `scene.lines` | `scene.lines(id, { source, x?, y?, z?, color_col?, colormap?, vmin?, vmax?, width?, strip? })` | O(1) cached `lines@1` batch up to `4,194,304` vertices, with `index = row` and `space = source_id` |

```luau
--!strict
return {
    draw = function(_ctx: UiContext): ()
        if plot.begin("Activation Map", { width = 420, height = 360, legend = false }) then
            plot.heatmap("act", "conv_map", { colormap = "viridis", min = 0.0, max = 1.0 })
            plot.finish()
        end
        if scene.begin("cloud_vp", 420, 360, { camera = "orbit" }) then
            scene.points("cloud", {
                source = "manifold",
                x = 1,
                y = 2,
                z = 3,
                color_col = 4,
                colormap = "turbo",
                size = 2.0,
            })
            scene.finish()
        end
    end,
}
```

### Host Loading Gate

Caliper presents each view as one complete frame. The C++ host checks every panel binding and every published resource of its draw programs. Each timed source supplies its latest complete publication at or before the cursor step. Static sources have no step stamp and serve every step. A UI piece can request an evaluation when its bound `live:eval.*` source has no result at or before the cursor.

An absent evaluation result returns nil before the first complete frame. After one, Caliper App retains the complete on-demand input set until its replacement is complete. A scalar history snapshot supplies one series sample at its recorded step.

When you open a project or an instrument, Caliper App identifies the selection in the next frame. The loading surface covers the work area until the visible panels have a complete frame. The surface uses the same colors, type, and activity mark as the panel controls.

After the first complete frame, a cursor move, scrub, new step, or tab selection keeps that frame until its replacement is complete. When the kept frame belongs to another step than the cursor step, the title strip of the panel shows a wait dot, the step of the kept frame and the current stage from the first held frame. A narrow strip drops the stage counts first and then the stage, but never the step. A panel without a title strip shows the same mark in its bottom right corner, and the browser shows it there too. While a live run is followed, a newer step that is still arriving leaves the frame unmarked, because that is the normal flow. While a notice shows in the title strip, such as a refused command, a held panel shows no held mark. The page covers the instrument with one loading surface until the first frame in which no visible panel waits for its first complete frame. An empty state, an error card, Source Unavailable and a refusal are complete answers, and a control does not count. After that frame, the page does not cover the instrument again. A panel without a frame, such as a panel that a tab shows for the first time, shows its own loading surface, and the other panels keep full strength. Another run or another instrument starts again from the page cover, and no frame of the old run or instrument stays. While a loader keeps the session busy, a panel keeps its frame, or shows its loading surface when it has no frame yet. An unavailable source or a cursor before the retained history removes the held frame and restores the loading surface.

Each stage has a name. A stage can also report a completed count and a total. For example, the interface stage counts pieces, and the transfer stage counts distinct sources. Two panels that use the same source count it once. A step wait shows the current step. Caliper App shows a target only when the run supplies one.

A scan piece calls `ui.scan_progress(completed, total)` until it has a complete result. An adaptive scan calls `ui.scan_progress()` when later passes depend on earlier results. Caliper sends the evaluation requests and holds the scan display and state writes. The project presents the result after linked panels read the final values.

A piece can test `ctx.can_evaluate` before it starts a model scan. This field is false in a frozen replay. Its controls can still use the stored inputs.

A piece can read `ctx.run_state` to learn what the attached run does now. The field holds one of the words of `run.state`: `none`, `running`, `pausing`, `paused`, `stepping` or `finished`. The value `none` means a script is attached but has not made its first step. The field is nil when no script is attached, and the field is nil after the run's script exits or fails, because Caliper App has no separate state for an ended run. Caliper App reads it in the same frame as the sources. Caliper Web gives the same values with one difference: it sets the field only when the panel's instrument is the open document, so a UI panel of another instrument reads nil there while a run is attached.

The bar advances from reported units. If a piece discovers another source, the count changes and the bar holds its previous fill until the new ratio exceeds it. A stage without a total shows a moving mark and elapsed time. A counted stage also shows them when its ratio cannot advance the held fill. Time alone adds no fill.

For each saved instrument, the app uses the stage durations from its last complete cold load on this machine. If the previous load has no duration for a stage, its own measured fraction can advance the bar. The app reads that record once per selection and stores new durations in its local data folder. A canceled load or a wait over retained content keeps the previous record.

A paused run shows how to resume. A finished run offers its final data for inspection, and an ended run shows how to start again. Caliper App can show this state in a strip above a complete view. An unavailable source keeps its recovery instructions.

Caliper holds a complete candidate until its GPU queue completes the uploads. It also checks the renderer status of ImGui textures. Then the complete candidate replaces the surface.

During a live run, the last complete frame stays visible while a new step arrives. Its textures stay immutable until the replacement is ready. The same cache supports recovery after a runaway guard. Only the evaluation requests of a scan can leave an incomplete candidate. Scene previews use private values and cursor history until the complete frame appears.

Retained draw resources stay on the GPU in Caliper App and Caliper Web. Caliper uploads retained versions before the first complete frame. A cursor change selects an existing allocation and does not wait for an upload. Immutable source textures also stay resident while their history owns the source bytes. Ordinary scene draws do not create an upload barrier.

Resident allocations count against `draw.memory_mb` or the UI memory guard. History eviction releases unused versions. Source textures also use the registered cache limits for entries and bytes. A guard breach follows the existing program refusal or recovery path.

Controls remain active when Caliper can retain the complete source input. They read the displayed snapshot while newer data waits. Caliper retains external program resources and uniforms for this frame. Borrowed entity scenes and source buffers without ownership use pixel replay until a complete replacement arrives.

Caliper waits for a new managed run to connect. A training script can announce views during its first step. Caliper waits for these announcements until the script reports another checkpoint or pauses. A declared live source stays pending while its producer can publish. If the producer exits or its program stops or refuses to run, missing data becomes unavailable. Completed snapshots stay available at their published steps.

A script can choose a source during its draw call. If that source is missing and is not an on-demand bound source, Caliper removes the candidate before presentation. Bind every required source in the panel or program declaration. This gives Caliper the complete dependency set before execution.

Borrowed scenes contribute their entity sources to the enclosing gate. Caliper App checks retained program dependencies before the next draw, including programs from borrowed panels. Caliper Web uses the C++ readiness result to retain complete data for ordinary panels.

`blueprint.check` inspects each candidate, and gesture replay checks each captured frame. If any panel still waits for data or reports `partial_frame`, `blueprint.check` returns `ok` as `false`. The `blueprint.lint_partial_frame` code reports a candidate that Caliper cannot retain. The loading gallery covers source arrival, live replacement, unavailable sources, and a scrub through 51 retained steps at 960 by 600 pixels.

### Host Gestures

The C++ runtime owns pointer capture, drag constraints, region selection, and `Escape` cancellation in `src/host/ui_piece/ui_gestures.{h,cpp}`. Native targets and `caliper-views.wasm` compile this same gesture store. `canvas.drag`, `canvas.brush`, `canvas.lasso`, and `canvas.mark` work inside `canvas.begin`, `canvas.reserve`, `plot.begin`, and `scene.begin`. Inside `plot.begin`, active host gestures suppress ImPlot pan, box-select, wheel zoom, and double-click fit automatically. Inside `scene.begin`, active host gestures suppress left-drag `SceneView` orbit and pan automatically. `canvas.input()` and `canvas.local_pointer()` remain available for raw pointer loops.

`canvas.drag(id, x, y, opts?)` owns press, grab offset, out-of-bounds capture, release, and `Escape` cancellation for any handle `id`. Set `button = "right"` for an erase stroke. The default is `"left"`. Capture keeps its original button until release or cancellation.

A drag starts when a press on the selected button matches `canvas.hit() == id` or lands within `opts.radius` pixels of `(x, y)`. The runtime stores the pre-drag origin and grab offset, thus the handle never jumps on press. When the user presses `Escape` during a drag, `canvas.drag` returns `(origin_x, origin_y)` with `cancelled = true` and `changed = true`.

`DragOpts` constrains motion in `"pixels"`, `"plot"`, or `"world"` space and defaults to `canvas.get_space()`. Set `axis = "x"` or `"y"` to lock motion along one axis from the press origin. Set `path` to a polyline `{ { x1, y1 }, ... }` to project motion onto segments and report arc-length `t` in `[0, 1]`. Use `min_x`, `max_x`, `min_y`, and `max_y` to clamp coordinates. Use `snap_x`, `snap_y`, or `snap_values` to quantize coordinates or path progress `t`.

`canvas.brush(id, opts?)` and `canvas.lasso(id, opts?)` select marks on the same frame across `canvas`, `plot`, and `scene` scopes. Script-drawn marks register centers through `key` on `FillOpts`, `StrokeOpts`, `CanvasTextOpts`, `ImageOpts`, or `PlotSpec`. Series calls (`plot.scatter`, `plot.bars`, and `plot.line`) also accept `keys`, and scripts can register marks with `canvas.mark` or `opts.marks`. Both gestures filter by optional `key_space` and return `(enclosed_keys, state)` on the same frame. When the user presses `Escape`, the gesture cancels and restores the previous selection. An empty click clears the selection unless `clear_on_click` is `false`.

`canvas.brush` draws a Sternbild selection box (`theme.accent` at `0.14` alpha and a `1 px` `theme.accent` border) unless `opts.draw` is `false`. Inside `plot.begin`, `RegionGestureState.plot_bounds` reports the brushed axis domain. `canvas.lasso` decimates points at `2.0 px` minimum spacing up to `32,768` vertices (`limits::kGestureLassoVerticesMax`) and tests marks with even-odd point-in-polygon math. Unless `opts.draw` is `false`, `canvas.lasso` paints a closed Sternbild fill with a `theme.ground` halo and a `theme.accent` stroke. Inside `scene.begin`, both gestures also publish `UiRegionGesture` to `UiSceneProvider::stage_region_gesture` for GPU selection passes. Static lint (`ui_lint.cpp`) treats `canvas.drag`, `canvas.brush`, and `canvas.lasso` as first-class continuous gestures.

### Linked Key Spaces

Any mark in `canvas`, `plot`, `ui.image`, or `scene` can carry a `key` inside a named key space. A key is a finite number or a non-empty string (`PickKey`). When a view binds a blueprint source slot, its key space defaults to the root source ID. Its key defaults to the zero-based row or texel index. Two panels that read one source thus share hover and selection with zero script code.

Script-drawn marks accept optional `key`, `keys`, `key_space`, `auto_highlight`, and `selectable` fields on their option tables. When `key_space` matches a bound source slot, the runtime maps it to that root source ID. When no source binds, `key_space` defaults to `"default"`. `canvas.mark(x, y, w, h, opts)` places an invisible keyed hit region over custom drawings.

The center form, `canvas.mark(key, x, y, opts?)`, registers a point for brush and lasso tests. The rectangle form requires `opts.key` and also supports hover, click, and automatic highlights. Both forms and the gestures use `key_space`, with the same source-slot resolution as linked picks.

`BlueprintRuntime` stores shared hover and selection state per key space and increments a monotonic `version` integer on each change. A clear call on hover or selection also increments `version`, thus scripts detect every state change without stale caches. Hover and click hit tests run directly during `VectorSurface`, `plot`, `image`, and `scene` draws on the same frame. Because `BlueprintRuntime::draw` draws the pointer-hovered panel first, sibling panels highlight the active key in that exact frame.

Every view in the same key space highlights active keys automatically with Sternbild tokens (`theme.focus` for hover and `theme.accent` for selection). Set `auto_highlight = false` on a mark option table to suppress automatic highlight while hover and click events stay active. Set `selectable = false` to emit hover events without selection writes on click. Declarative `scene` panels with entities also receive active integer keys from shared source spaces on the same frame.

| Function | Signature | Behavior |
|---|---|---|
| `picks.hovered` | `picks.hovered(space_or_panel?) -> PickData?` | Returns active hover for a space or panel, or latest hover when omitted, with `version`, `space`, and `key` |
| `picks.selection` | `picks.selection(space_or_panel?) -> PickData?` | Returns active selection for a space or panel, or latest selection when omitted, with `version`, `space`, `key`, and `keys` |
| `picks.hover` | `picks.hover(target?)` | Sets or clears hover in a key space from a `PickKey`, `PickTarget` table, or `nil` |
| `picks.select` | `picks.select(target?)` | Sets or clears single-key or multi-key selection from a `PickKey`, `PickTarget` table, or `nil` |
| `picks.version` | `picks.version(space?) -> number` | Returns the monotonic integer version for one space or the global version when omitted |

```luau
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local aw, ah = ui.avail_size()
        if plot.begin("Scatter", { width = aw, height = ah - 24, legend = false }) then
            plot.scatter("rows", "probe", { x = 1, y = 2, marker_size = 7 })
            plot.finish()
        end
        local h = picks.hovered("probe")
        local ver = picks.version("probe")
        ui.text_mono(string.format("hover=%s v=%d", h and tostring(h.key) or "none", ver))
    end,
}
```

Key arrays count against the cumulative resource element guard. Each array also retains its `4,096`-entry bound.
Highlight strokes count against the vector primitive guard. A failed frame preserves shared picks and their versions while `UiPanelHost` replays the last good frame.
Furniture modules share the same VM, source aliases, and key spaces as the caller.

### GPU Mask Access

Mask exports, GPU readbacks, and CPU mask construction share an 8 MiB byte guard per panel frame.
The registry marks this allowance as an estimate.
Gesture result keys and lasso coordinates count against the cumulative resource element guard.
A failed frame restores GPU masks and their snapshot versions before `UiPanelHost` replays the last good frame.
`UiSceneHost` retains an immutable script snapshot and a GPU copy during each frame attempt.

A draw piece imports `pick@2` to read the GPU mask for its key space.
Each backend owns one buffer per active key space.
Numeric keys range from zero through 4,194,303.
Each key uses one bit after a four-word header.
The header holds the hovered key, selected count, key capacity, and version.
The released `pick@1` module retains its list of 256 entries.

`pick::hovered(key)` tests the hovered key, and `pick::selected(key)` tests a selection bit in constant time.
Keys outside the buffer capacity return `false`.
`pick::selected_count()` returns the count, and `pick::id(item)` supplies the ID output of a pick pass.
`pick::key(item)` resolves an explicit numeric key for a mark.

`pick::secondary_key(item)` returns the other endpoint key for a line, or `0xffffffffu` when no second key exists.
`scene.lines` highlights match either endpoint key when keys identify vertices.
`pick::color(color, key)` applies the theme hover or selection color.
Hover blends the mark color with the theme color at half strength.
Selection uses the full theme color and takes priority when a key also has hover.
A draw without a shared mask reads an empty selection.

The ID pass runs before the GPU copies the pointer ID into the mask.
The ID image stores item indices, and the copy maps each item to its mark key.
Thus, sparse keys such as `10` and `20` retain their meaning through hover, selection, and script readback.
The final color pass reads that mask on the same queue.
Camera, tensor, and key changes refresh the hit under a stationary pointer.
Brush and lasso passes test projected positions without a depth test.
Thus, selection includes hidden and overlapping marks.
Points use their centers, and lines use their midpoints.
Positions with nonfinite coordinates or positions behind the near plane do not pass the test.

All GPU views on one backend show a changed mask in the gesture frame.
This scope includes instrument panels in Caliper App and views inside one mount in Caliper Web.
Separate browser mounts do not share a backend.
Cross-mount sharing belongs to the Browser Parity milestone, M22.
Native canvas and plot highlights use a blocking snapshot in the gesture frame.
Stock `points` panels use this snapshot and retain source row keys after sampling.
Stock `scene` panels share the GPU mask with UI views.
Both stock panels show linked hover and lasso results in the gesture frame.
Browser canvas and plot highlights use the latest completed asynchronous snapshot.
Escape restores the previous region, including an empty selection.
Views retain their mask buffers while their draw resources reference them.
Unused masks retire after one complete frame without a consumer.

### Custom Position Function

A custom draw program declares its position function in `draw.pick` and imports `pick@2`.
The function returns world coordinates in `xyz` and a positive validity flag in `w`.
The function can read the program resources and parameters.
A custom program without this function supports GPU hover and click only.
Use `scene.begin` with `key_space` to bind a custom program to a named space.
Without that option, the draw runtime uses the first bound input.

```toml
imports = ["pick@2"]

[draw]
pick = { resource = "points", fields = ["index"], position = "item_position" }
```

```wgsl
fn item_position(item: u32) -> vec4<f32> {
    return vec4<f32>(points[item].position.xyz, 1.0);
}
```

### Script Mask Snapshot

`picks.count(space?)` returns the selected count and snapshot version.
`picks.mask(space?)` returns a Luau buffer and the same version, or `nil` when no snapshot exists.
Bit `key & 7` in byte `key >> 3` identifies a selected numeric key.
`picks.is_selected(key, space?)` tests one numeric key or a legacy string key.
Source slot names resolve to their shared key space.
Omit the space to read the latest snapshot.

Caliper App submits a fence after its color passes and CPU writes, then waits before it copies the mask.
A script after `scene.finish()` can read the new selection in that frame.
Caliper Web returns the last completed copy while the next copy remains in flight.
A version describes the returned count and bits, and never describes an incomplete copy.
Keep the previous result until the version changes.

Gesture replay waits for the final snapshot with a ten-second hang guard.
The checks impose no frame-count or frame-time limit.
Native Metal published the snapshot in the gesture frame.
The final snapshot delay reached three frames on hardware WebGPU for one million rows.
SwiftShader reached four frames with 10,000 rows.

CPU highlights and the selection version converged within four frames on hardware WebGPU and six frames in the full SwiftShader suite.
The replay checks both GPU views against independent expected highlights on every gesture frame, including empty selections.
These delays describe one replay measurement. They are not performance limits.

The native gallery selected 715,300 of 1,000,000 points, exactly equal to the CPU reference count.
Its last lasso dispatch took 0.962417 ms.
The blocking readback took 8,475.62 microseconds for a 125,016-byte snapshot and includes the wait for prior color passes.
The machine used an Apple M5 Max, with 80 percent free memory and load averages of 3.64, 4.13, and 4.28.
These values are one replay measurement, not performance limits.
The gallery includes CPU canvas and plot marks, and checks all four views in the gesture frame.

```luau
local count, version = picks.count("manifold")
local mask, mask_version = picks.mask("manifold")
assert(mask == nil or version == mask_version)
ui.text(string.format("%d selected", count))
```

### Theme Tokens, Data Access, Picks, and Commands

Five additional modules expose Sternbild design tokens, blueprint data, the step cursor, linked picks, and typed commands. Every color token in `theme` is a read-only packed `RGBA8` integer from `sternbild_tokens.h` and `src/host/ui/sternbild_theme_colors.inc`. `theme.colormap(name, t)` evaluates all 16 built-in colormaps from `scripts/shared_colors.json` through `src/host/gfx/colormap_tables.h`. `theme.rgba(r, g, b, a?)` packs byte channel values from `0` to `255` into an `RGBA8` integer, and `theme.with_alpha(color, alpha)` replaces the alpha byte.

State and source tables connect a UI piece to the open blueprint session without raw pointers. `state.get(id)` and `state.set(id, value)` read and update session `ValueStore` (`src/builder/include/caliper_builder/session/values.h`). `params.get(name)` reads resolved `[[program]]` parameters and reference bindings. `sources.series(slot)`, `sources.tensor(slot)`, `sources.table(slot)`, and `sources.resource(name)` expose read-only snapshots at the active time cursor step. Through `sources.resource(name)`, a script also reads published `[[resources]]` from a companion `derive.wgsl` half.

Frame metadata, cursor state, and linked selections arrive through `ctx`, `cursor`, and `picks`. The `ctx` table supplies `ctx.width`, `ctx.height`, `ctx.dt`, `ctx.frame`, `ctx.step`, and `ctx.viewer_only`. `cursor.get()` returns a read-only `CursorInfo` table with the active step, kept step bounds, live flag, playback state, and kept `steps` array. `cursor.set(target)` jumps to a step number or applies a `CursorSetOpts` table, `cursor.step(delta)` steps through kept history, and `cursor.follow()` resumes live mode. `picks.selection(space_or_panel?)` and `picks.hovered(space_or_panel?)` read versioned picks across key spaces, while `picks.select(target?)`, `picks.hover(target?)`, and `picks.version(space?)` update or query pick state.

Interactive writes use two paths: `state.set`, `picks.select`, and `cursor.*` update values directly, and `cmd.run(name, args?)` queues typed commands. Each `cmd.run` call appends a typed request to a per-frame buffer and never invokes session code inside Dear ImGui. After panel draw finishes, `BlueprintRuntime` drains that buffer into `CommandQueue` (`src/builder/include/caliper_builder/commands/queue.h`). Every command thus runs through schema validation, `CommandJournal` (`src/builder/include/caliper_builder/commands/journal.h`), `CommandHistory` (`src/builder/include/caliper_builder/commands/history.h`), and `run.start` review cards, while `run.fork` refuses until the Training Debugger arrives. Offscreen `panel.render` frames suppress outbound commands completely. In Caliper Web, `ctx.viewer_only` is `true`, `cmd.run` sends no HTTP write requests, and `state.set`, `picks.select`, and `cursor.*` stay local to the page.

| Module | Members and Signatures | Scope and Access |
|---|---|---|
| `theme` (Colors) | `ground`, `deep`, `plate`, `plate_hover`, `rule`, `rule_faint`, `text`, `secondary`, `faint`, `accent`, `line`, `flat_point`, `warning`, `status_error`, `error_text`, `status_run`, `status_wait` | Read-only packed Sternbild color tokens |
| `theme` (Metrics) | `ui_size`, `small_size`, `mono_size`, `text_scale`, `row_height`, `pad`, `gap` | Read-only scaled font metrics and layout spacing |
| `theme` (Helpers) | `theme.colormap(name, t)`, `theme.rgba(r, g, b, a?)`, `theme.with_alpha(color, alpha)` | Evaluates 16 built-in colormaps, packs RGBA channels, and updates alpha |
| `state` | `state.get(id)`, `state.set(id, value)` | Session `ValueStore` in Caliper App, page-local `localState` in Caliper Web |
| `params` | `params.get(name)` | Read-only resolved program parameters and blueprint references |
| `sources` | `sources.series(slot)`, `sources.tensor(slot)`, `sources.table(slot)`, `sources.resource(name)` | Read-only data snapshots and published piece resources at `ctx.step` |
| `ctx` | `ctx.width`, `ctx.height`, `ctx.dt`, `ctx.frame`, `ctx.step`, `ctx.viewer_only`, `ctx.run_state` | Read-only per-frame panel dimensions, timing, cursor step, viewer flag, and run state (`none` means attached before the first step, nil means no run is attached) |
| `cursor` | `cursor.get()`, `cursor.set(target)`, `cursor.step(delta)`, `cursor.follow()` | Read-only `CursorInfo` snapshot and continuous step scrub in Caliper App and Caliper Web |
| `picks` | `picks.selection(space_or_panel?)`, `picks.hovered(space_or_panel?)`, `picks.select(target?)`, `picks.hover(target?)`, `picks.version(space?)`, `picks.count(space?)`, `picks.mask(space?)`, `picks.is_selected(key, space?)` | Versioned linked hover and selection state across key spaces |
| `anim` | `anim.value(id, target, opts?)`, `anim.vec2(id, tx, ty, opts?)`, `anim.settled(id?)` | Deterministic host-owned eased channels per VM |
| `cmd` | `cmd.run(name, args?)` | Queues typed command-table calls into `CommandQueue` after draw completes |

### Motion and Easing

The `anim` module gives UI pieces deterministic, host-owned motion in Caliper App and Caliper Web (`src/host/ui_piece/ui_anim.h`). Each `UiVm` keeps an internal channel table outside the Luau heap. The table holds at most `262,144` live channels (`piece_ui_anim_channels_max` in `registry/limits.toml`) and evicts least-recently-used entries when full.

`anim.value(id, target, opts?)` tracks one numeric channel across frames. On the first call for `id`, it sets the initial value to `opts.from` if present, or to `target` if not. When `target` moves past `opts.epsilon` (default `1e-4`), the channel starts a new curve from its current value. Each frame adds `ctx.dt` once per channel and clamps non-finite `target`, `duration`, and `dt` values safely without `NaN` propagation. A `duration` of `0` snaps directly to `target`, and the default `duration` is `0.22` seconds.

Three curves in `AnimCurve` match `easing@1` (`src/builder/programs/library/lib/easing/1.wgsl`):

- **Out cubic** (`"out_cubic"`, default): Evaluates `1 - (1 - x)^3` for fast initial motion with a smooth arrival.
- **Smooth** (`"smooth"`): Evaluates `x * x * (3 - 2 * x)` for symmetric ease-in and ease-out motion.
- **Linear** (`"linear"`): Evaluates `x` for constant-rate motion over `duration`.

`anim.vec2(id, tx, ty, opts?)` drives two synchronized channels, `id .. ":x"` and `id .. ":y"`, and returns `(x, y)`. `anim.settled(id?)` returns `true` when channel `id` reaches its target, or when all channels from the current or previous frame reach their targets. After `draw(ctx)` finishes, `UiFrameResult` and `UiPanelDrawOutput` expose `anim_settled` to C++ hosts and `blueprint.check`.

In `blueprint.check`, `"op": "settle"` advances at least one frame at fixed `dt` (default `1/60` s) until every UI panel reports `anim_settled == true`. The step runs up to `frames` iterations (default `60`, maximum `240`, `blueprint_check_gesture_settle_frames_max` in `registry/limits.toml`). Each channel advances only from fixed `dt`, thus two runs with identical scripts render identical frames. Each `replay` entry also records `anim_settled`.

| Function | Signature | Behavior |
|---|---|---|
| `anim.value` | `anim.value(id, target, opts?) -> number` | Eases one channel toward `target` with `AnimOpts` |
| `anim.vec2` | `anim.vec2(id, tx, ty, opts?) -> (number, number)` | Eases synchronized `id .. ":x"` and `id .. ":y"` channels |
| `anim.settled` | `anim.settled(id?) -> boolean` | Reports `true` when `id` or all recent active channels reach their targets |

### Host-Loaded Furniture Modules

Six read-only Luau furniture modules (`axis`, `colorbar`, `legend`, `class_bars`, `tensor_view`, and `state_typed`) load into every UI piece VM from `src/host/ui_piece/ui_host_modules.cpp`. The runtime compiles their `--!strict` bytecode once through `std::call_once` and installs them on the main VM state after C host globals register. A recursive `deep_freeze_table` pass marks every reachable module table and metatable read-only before `luaL_sandbox(L)` seals the shared environment. Scripts thus read module functions and defaults directly with zero `require` calls and zero mutable shared state across frames.

Every furniture module uses only Sternbild `theme` tokens and checks all numeric inputs for finiteness before draw calls run. Each visual module renders a defined, overlap-free state for empty, NaN, constant (`min == max`), and oversized or truncated data. In `src/host/ui_piece/ui_defs.h`, `read`-qualified option and item record types let strict scripts pass table literals and arrays without mutable casts. Both native builds and `caliper-views.wasm` compile the same `ui_host_modules.cpp` translation unit.

| Module | Function Signatures | Defined Bad-Data States |
|---|---|---|
| `axis` | `axis.ticks(lo, hi, max_ticks?) -> { number }`, `axis.format_tick(v) -> string`, `axis.draw_x(x, y, w, lo, hi, opts?)`, `axis.draw_y(x, y, h, lo, hi, opts?)` | Empty `"No range"`, NaN amber badge, constant midpoint tick, `"Trunc"` badge and compact scientific ticks |
| `colorbar` | `colorbar.draw(x, y, w, h, cmap, lo, hi, opts?)` | Empty hatched strip with `"No data"`, NaN hatched strip and `"NaN"` badge, constant midpoint fill and tick, `"Truncated"` badge |
| `legend` | `legend.draw(x, y, w, items?, opts?) -> string?` | Empty `"No series"` pill, NaN color fallback to `theme.series_color(i)`, single-item swatch, oversized `"+N more"` pill |
| `class_bars` | `class_bars.draw(x, y, w, h, probs_or_logits?, opts?) -> number?` | Empty `"Waiting for scores"`, NaN badge with amber-bordered slots, constant `"Uniform"` badge, oversized `"Top K of N"` badge |
| `tensor_view` | `tensor_view.draw(id, x, y, w, h, tensor_or_values?, opts?) -> TensorViewState` | Empty hatched `"Empty tensor"` frame, diagonal-slashed NaN cell masks and `"NaN"` badge, constant `"Constant <v>"` caption, downsampled `"Truncated"` badge |
| `state_typed` | `state_typed.number(id, fallback, min?, max?) -> number`, `state_typed.int(id, fallback, min?, max?) -> number`, `state_typed.bool(id, fallback) -> boolean`, `state_typed.str(id, fallback, max_len?) -> string`, `state_typed.numbers(id, fallback, max_len?) -> { number }` | Rejects absent, wrong-type, or non-finite values, clamps numeric bounds, rounds integers, truncates strings, and filters non-finite array entries |

`class_bars.draw` uses horizontal rows by default. Set `orientation = "vertical"` for a compact chart with class labels below the bars. Hover a bar for its probability.

### Same-Frame Continuous Channel

Interactive controls inside `ui.luau` drive GPU views and step history through a direct continuous channel. Caliper App previews state writes before GPU scene panels draw. A panel with stamped UI sources keeps its scene at the input step until that complete frame commits the cursor write. The next frame selects the new step for labels, images, and scene resources together. Panels without stamped UI sources can preview cursor writes before the scene draw. These direct writes create zero review cards, zero `CommandJournal` entries, and zero `CommandHistory` undo steps.

Caliper Web mirrors this continuous channel inside the browser page with zero HTTP write requests. Each `panel.data` response for `ui` and `scene` panels carries `cursor_info`, thus the page knows the kept step range immediately. When a UI piece calls `state.set(id, value)`, `BlueprintPage` updates `localState` and pushes `{ op: "params" }` to `ProgramViews` synchronously. When a UI piece calls `cursor.set(target)`, `cursor.step(delta)`, or `cursor.follow()`, `BlueprintPage` updates `localCursor`, syncs sibling UI pieces, and calls `ProgramViews.setCursor`. `WebPrograms` holds a step-ordered ring of kept resource versions up to the `keep` limit of each piece (at most 4,096 steps). Both `state.set` and `cursor.*` writes thus change the WebGPU scene pixels on the next animation frame.

### Option and Record Types

The embedded `.d.luau` declarations define exact field names and types for every option table, data snapshot, and pointer input record (`src/host/ui_piece/ui_defs.h`). `piece.check` rejects unknown keys or mismatched field types before any panel frame executes. In `CanvasInput`, `ImageInput`, and `SceneInput`, `down`, `clicked`, `double_clicked`, and `released` are `boolean` values for the left mouse button. The `buttons_down`, `buttons_clicked`, `buttons_double_clicked`, and `buttons_released` fields contain read-only `MouseButtons` tables for the `left`, `right`, and `middle` buttons.

`CanvasInput` also provides `pressed`, `dragging`, `buttons_pressed`, `origin_x`, `origin_y`, and `hit`, and `ImageInput` omits those six fields. On the left mouse button, `pressed` is `true` on the button-down frame, while `clicked` is `true` only on release without drag. `origin_x` and `origin_y` record the press position inside the canvas box, and `dragging` is `true` during an active left-button drag. `hit` holds the topmost hit ID from the previous frame of that canvas, or `nil` when no shape matched.

| Type Name | Fields |
|---|---|
| `UiContext` | `width: number`, `height: number`, `dt: number`, `frame: number`, `step: number?`, `viewer_only: boolean`, `can_evaluate: boolean`, `run_state: string?` |
| `SliderOpts` | `logarithmic: boolean?`, `format: string?` |
| `InputTextOpts` | `hint: string?`, `max_length: number?`, `enter_only: boolean?` |
| `TableOpts` | `borders: boolean?`, `row_bg: boolean?`, `resizable: boolean?`, `scroll_y: boolean?`, `width: number?`, `height: number?` |
| `AreaOpts` | `order: number?`, `bg: number?`, `border: boolean?`, `padding: number?`, `scroll: boolean?`, `interactive: boolean?` |
| `PlotOpts` | `width: number?`, `height: number?`, `x_label: string?`, `y_label: string?`, `x_min: number?`, `x_max: number?`, `y_min: number?`, `y_max: number?`, `x_log: boolean?`, `y_log: boolean?`, `legend: boolean?` |
| `PlotSpec` | `color: number?`, `line_weight: number?`, `fill_color: number?`, `fill_alpha: number?`, `marker: string?`, `marker_size: number?`, `bar_size: number?`, `horizontal: boolean?`, `key: PickKey?`, `keys: PickKeyList?`, `key_space: string?`, `source: string?`, `x: ColumnRef?`, `y: ColumnRef?`, `auto_highlight: boolean?`, `selectable: boolean?` |
| `HeatmapOpts` | `colormap: string?`, `scale_min: number?`, `scale_max: number?`, `min: number?`, `max: number?`, `label_format: string?`, `x_min: number?`, `x_max: number?`, `y_min: number?`, `y_max: number?`, `col_major: boolean?`, `selectable: boolean?`, `key_space: string?`, `auto_highlight: boolean?` |
| `PlotDragOpts` | `color: number?`, `thickness: number?`, `size: number?`, `no_fit: boolean?`, `no_inputs: boolean?`, `delayed: boolean?` |
| `PlotLimits` | `x_min: number`, `x_max: number`, `y_min: number`, `y_max: number` |
| `CoordSpace` | `"pixels" \| "plot" \| "world"` |
| `MarkKey` | `number \| string` |
| `CanvasMarkOpts` | `key: PickKey?`, `key_space: string?`, `id: string?`, `hit_padding: number?`, `space: CoordSpace?`, `z: number?`, `auto_highlight: boolean?`, `selectable: boolean?` |
| `DragOpts` | `button: ("left" \| "right")?`, `space: CoordSpace?`, `z: number?`, `axis: ("x" \| "y")?`, `path: { { number } }?`, `min_x: number?`, `max_x: number?`, `min_y: number?`, `max_y: number?`, `snap_x: number?`, `snap_y: number?`, `snap_values: { number }?`, `radius: number?` |
| `DragState` | `active: boolean`, `started: boolean`, `changed: boolean`, `released: boolean`, `cancelled: boolean`, `hovered: boolean`, `dx: number`, `dy: number`, `t: number?` |
| `GestureMark` | `key: MarkKey`, `x: number`, `y: number`, `z: number?`, `key_space: string?` |
| `BrushOpts` | `space: CoordSpace?`, `z: number?`, `key_space: string?`, `draw: boolean?`, `clear_on_click: boolean?`, `marks: { GestureMark }?` |
| `LassoOpts` | `space: CoordSpace?`, `z: number?`, `key_space: string?`, `draw: boolean?`, `clear_on_click: boolean?`, `marks: { GestureMark }?` |
| `RegionBounds` | `x0: number`, `y0: number`, `x1: number`, `y1: number` |
| `RegionGestureState` | `active: boolean`, `started: boolean`, `changed: boolean`, `released: boolean`, `cancelled: boolean`, `cleared: boolean`, `has_selection: boolean`, `x0: number`, `y0: number`, `x1: number`, `y1: number`, `plot_bounds: RegionBounds?`, `points: { { number } }?` |
| `ImageOpts` | `width: number?`, `height: number?`, `colormap: string?`, `min: number?`, `max: number?`, `border: boolean?`, `selectable: boolean?`, `space: CoordSpace?`, `z: number?`, `key: PickKey?`, `key_space: string?`, `auto_highlight: boolean?` |
| `FillOpts` | `rule: string?`, `id: string?`, `hit_padding: number?`, `screen_space: boolean?`, `space: CoordSpace?`, `z: number?`, `key: PickKey?`, `key_space: string?`, `auto_highlight: boolean?`, `selectable: boolean?` |
| `StrokeOpts` | `join: string?`, `cap: string?`, `miter_limit: number?`, `screen_space: boolean?`, `id: string?`, `hit_padding: number?`, `space: CoordSpace?`, `z: number?`, `key: PickKey?`, `key_space: string?`, `auto_highlight: boolean?`, `selectable: boolean?` |
| `CanvasTextOpts` | `mono: boolean?`, `size: number?`, `align_x: number?`, `align_y: number?`, `id: string?`, `space: CoordSpace?`, `z: number?`, `key: PickKey?`, `key_space: string?`, `auto_highlight: boolean?`, `selectable: boolean?` |
| `CanvasLocalPointer` | `hovered: boolean`, `active: boolean`, `x: number`, `y: number`, `dx: number`, `dy: number`, `origin_x: number`, `origin_y: number`, `drag_x: number`, `drag_y: number`, `down: boolean`, `pressed: boolean`, `dragging: boolean`, `released: boolean`, `clicked: boolean`, `double_clicked: boolean` |
| `SceneOpts` | `camera: string?`, `interactive: boolean?`, `y_down: boolean?`, `center_x: number?`, `center_y: number?`, `half_height: number?`, `lock_view: boolean?`, `target: { number }?`, `distance: number?`, `azimuth: number?`, `elevation: number?`, `up: string?`, `axes: boolean?`, `labels: boolean?`, `scale_bar: boolean?`, `program: string?`, `panel: string?`, `live_scene: string?` |
| `ScenePointsOpts` | `xs: { number }?`, `ys: { number }?`, `zs: { number }?`, `colors: { number }?`, `color: number?`, `radii: { number }?`, `size: number?`, `source: string?`, `x: ColumnRef?`, `y: ColumnRef?`, `z: ColumnRef?`, `color_col: ColumnRef?`, `size_col: ColumnRef?`, `colormap: string?`, `vmin: number?`, `vmax: number?`, `key: PickKey?`, `keys: PickKeyList?`, `key_space: string?`, `auto_highlight: boolean?`, `selectable: boolean?` |
| `SceneLinesOpts` | `xs: { number }?`, `ys: { number }?`, `zs: { number }?`, `colors: { number }?`, `color: number?`, `width: number?`, `strip: boolean?`, `source: string?`, `x: ColumnRef?`, `y: ColumnRef?`, `z: ColumnRef?`, `color_col: ColumnRef?`, `colormap: string?`, `vmin: number?`, `vmax: number?`, `key: PickKey?`, `keys: PickKeyList?`, `key_space: string?`, `auto_highlight: boolean?`, `selectable: boolean?` |
| `SeriesData` | `x: { number }`, `y: { number }` |
| `TensorData` | `shape: { number }`, `dtype: string`, `values: { number }`, `truncated: boolean?`, `generation: number?` |
| `TableData` | `columns: { string }`, `rows: { { any } }`, `total_rows: number`, `truncated: boolean?` |
| `ResourceData` | `step: number`, `count: number`, `stride: number`, `width: number`, `height: number`, `fields: { string }`, `values: { any }`, `truncated: boolean?` |
| `PickKey` | `number \| string` |
| `PickKeyList` | `{ number } \| { string } \| { PickKey }` |
| `PickData` | `key: PickKey?`, `keys: { PickKey }?`, `panel: string?`, `version: number`, `entity: string?`, `space: string?`, `index: number?`, `row_id: number?`, `row: number?`, `column: number?`, `x: number?`, `y: number?`, `z: number?`, `value: number?`, `step: number?`, `annotation: string?`, `program: string?`, `item: number?`, `fields: { [string]: number }?` |
| `PickTarget` | `PickKey` or `{ clear: boolean?, key: PickKey?, keys: PickKeyList?, entity: string?, space: string?, index: number?, row_id: number?, row: number?, column: number?, x: number?, y: number?, z: number?, value: number?, step: number?, annotation: string?, fields: { [string]: number }? }` |
| `CursorInfo` | `step: number`, `first: number`, `latest: number`, `live: boolean`, `playing: boolean`, `speed: number`, `has_history: boolean`, `steps: { number }` |
| `CursorSetOpts` | `step: number?`, `live: boolean?`, `playing: boolean?`, `speed: number?` |
| `AnimCurve` | `"smooth" \| "out_cubic" \| "linear"` |
| `AnimOpts` | `duration: number?`, `curve: AnimCurve?`, `from: number?`, `epsilon: number?` |
| `CanvasRect` | `x: number`, `y: number`, `w: number`, `h: number` |
| `MouseButtons` | `left: boolean`, `right: boolean`, `middle: boolean` |
| `ModKeys` | `ctrl: boolean`, `shift: boolean`, `alt: boolean`, `super: boolean` |
| `CanvasInput` | `hovered: boolean`, `active: boolean`, `x: number`, `y: number`, `dx: number`, `dy: number`, `origin_x: number`, `origin_y: number`, `drag_x: number`, `drag_y: number`, `wheel: number`, `wheel_x: number`, `down: boolean`, `pressed: boolean`, `dragging: boolean`, `clicked: boolean`, `double_clicked: boolean`, `released: boolean`, `buttons_down: MouseButtons`, `buttons_pressed: MouseButtons`, `buttons_clicked: MouseButtons`, `buttons_double_clicked: MouseButtons`, `buttons_released: MouseButtons`, `mods: ModKeys`, `hit: string?` |
| `ImageInput` | `hovered: boolean`, `active: boolean`, `x: number`, `y: number`, `dx: number`, `dy: number`, `drag_x: number`, `drag_y: number`, `wheel: number`, `wheel_x: number`, `down: boolean`, `clicked: boolean`, `double_clicked: boolean`, `released: boolean`, `buttons_down: MouseButtons`, `buttons_clicked: MouseButtons`, `buttons_double_clicked: MouseButtons`, `buttons_released: MouseButtons`, `mods: ModKeys`, `tex_x: number?`, `tex_y: number?` |
| `SceneInput` | `hovered: boolean`, `active: boolean`, `x: number`, `y: number`, `dx: number`, `dy: number`, `drag_x: number`, `drag_y: number`, `wheel: number`, `wheel_x: number`, `down: boolean`, `clicked: boolean`, `double_clicked: boolean`, `released: boolean`, `buttons_down: MouseButtons`, `buttons_clicked: MouseButtons`, `buttons_double_clicked: MouseButtons`, `buttons_released: MouseButtons`, `mods: ModKeys`, `pick: PickData?`, `hover_pick: PickData?` |
| `AxisOpts` | `max_ticks: number?`, `label: string?`, `tick_len: number?`, `color: number?`, `text_color: number?`, `show_line: boolean?`, `empty: boolean?`, `truncated: boolean?`, `side: string?`, `max_label_width: number?` |
| `ColorbarOpts` | `orientation: string?`, `steps: number?`, `max_ticks: number?`, `label: string?`, `empty: boolean?`, `has_nan: boolean?`, `truncated: boolean?`, `show_labels: boolean?` |
| `LegendItem` | `key: string?`, `label: string`, `color: number?`, `value: string?`, `active: boolean?`, `muted: boolean?` |
| `LegendOpts` | `orientation: string?`, `max_items: number?`, `max_height: number?`, `active_key: string?`, `empty_text: string?`, `swatch_size: number?`, `on_click_only: boolean?` |
| `ClassBarsOpts` | `labels: { read [number]: string }?`, `true_class: number?`, `pred_class: number?`, `index_base: number?`, `retained: boolean?`, `max_bars: number?`, `is_logits: boolean?`, `title: string?`, `empty_text: string?`, `truncated: boolean?`, `show_values: boolean?` |
| `TensorViewOpts` | `width: number?`, `height: number?`, `colormap: string?`, `min: number?`, `max: number?`, `colorbar: boolean?`, `show_caption: boolean?`, `title: string?`, `border: boolean?`, `truncated: boolean?`, `max_cells: number?` |
| `TensorViewState` | `hovered: boolean`, `clicked: boolean`, `row: number?`, `col: number?`, `value: number?`, `is_nan_cell: boolean`, `min: number?`, `max: number?`, `width: number`, `height: number`, `nan_count: number`, `empty: boolean`, `constant: boolean`, `truncated: boolean` |

In `FillOpts`, `rule` accepts `"nonzero"` (default) or `"evenodd"`. `id` sets an optional hit ID, and `hit_padding` adds a non-negative screen-pixel expansion for hit tests (default `0.0`). `screen_space` keeps circle and ellipse radii in surface pixels when `true` in `"plot"` or `"world"` space. `space` overrides the active `CoordSpace`, and `z` sets the default `"world"` depth (default `0.0`).

In `StrokeOpts`, `join` accepts `"miter"` (default), `"round"`, or `"bevel"`, and `cap` accepts `"butt"` (default), `"round"`, or `"square"`. `miter_limit` takes a positive ratio (default `4.0`), and `screen_space` keeps stroke thickness and circle or ellipse radii in pixels when `true`. The `space`, `z`, `id`, and `hit_padding` fields match `FillOpts`.

In `CanvasTextOpts`, `mono` selects the monospace font when `true` (default `false`). `size` sets the local pixel size, and `0` or omitted uses `theme.ui_size` or `theme.mono_size`. `align_x` and `align_y` set anchor fractions where `0.0` is left or top (default), `0.5` is center, and `1.0` is right or bottom. `id` sets an optional hit ID, and `space` and `z` map the text anchor in `"pixels"`, `"plot"`, or `"world"` space. In `ImageOpts`, `space` and `z` apply to `canvas.image`, while `ui.image` accepts only `"pixels"`.

### Live Model Evaluation

A UI piece evaluates interactive inputs on the watched model through `cmd.run("run.eval", args)`. The command accepts a flat numeric `values` array or a `{ source = "<slot>" }` source reference. It also accepts a Luau `buffer` up to `16 MiB` (`4,194,304` little-endian `float32` values). An optional `shape` array holds `1` to `8` positive integers, and defaults to `[count]` or the source shape when absent. A call with only `request_id` polls a retained reply without another forward pass.

Luau `buffer` values pass as binary sidecar payloads, not JSON number arrays, thus a `3x512x512` (`3 MiB`) input transfers cleanly. Payloads up to `16,384` elements use `data_b64` base64 chunks, and larger payloads use a Caliper Net v3.2 binary `Section` named `"input"`. `CommandJournal` stores compact metadata (`buffer_bytes` and `shape`, or `source` and `shape`) on both success and failure. A `3x512x512` `run.eval` buffer call writes a `213 B` journal line in `0.285 ms`.

`RunControls` keeps at most one `run.eval` request in flight on the wire for each requester. A request without a key is one requester, and each `key` of a scores request is another requester ([Requests by Key](#requests-by-key)). While the request of a requester waits for a reply, newer calls of that requester overwrite its single pending slot. When the reply arrives, the transport dispatches the newest pending input of that requester immediately. Rapid pointer drags thus stay responsive and never trigger `interpret.busy`.

A tensor snapshot exposes `generation`, the version of its served source. Zero means that the source has no version. A native instrument binds its own evaluation results through the usual `live:eval.*` names. The app keeps those results with the instrument that sends the request.

A native `cmd.run("run.eval", args)` call returns the ID of the new request. Call `sources.evaluation_id(slot)` to read the ID of a ready tensor. Compare the IDs before you display a result for new input. All tensors in one full reply carry the same ID. A held cursor reads that complete record at its retained step.

A scores request can take the full reply's ID as the third argument to `cmd.run`. The second value from `sources.evaluation_id(slot)` gives that ID on the scores reply. Use it when a panel displays scores beside the input from another reply. An explicit recording source can show legacy data through `run:<id>/eval.*`.

A classification evaluation also publishes `live:eval.classification` as one tensor. Each row contains the model step, flattened input, and class probabilities, in that order. A step of `-1` means that the step is unknown. The row pairs input and output in one snapshot, even when other panels submit evaluations. For MNIST, its shape is `[B, 795]`: one step, 784 normalized pixels, and ten probabilities.

A grayscale evaluation batch exposes every sample in the tiled `live:eval.input` source. A single sample keeps its two-dimensional image shape.

Each completed evaluation supplies `live:eval.input`, `live:eval.output`, `live:eval.probs`, and `live:eval.<module>.act` to the requester. The instrument's `live:eval.single.*` sources keep its most recent single-sample reply when a batch arrives. The shared views for external callers keep their own most recent single-sample reply. In `LiveCatalog`, 4-D `(B, C, H, W)` feature maps untile into `[C, H, W]` tensors for `sources.tensor(slot)`. `run.eval` carries `effect = "read"` and runs with no review card. [Read-Only Model Evaluation](../agents/run-control-and-events.md#read-only-model-evaluation)

```luau
--!strict
local pixels: { number } = table.create(784, 0.0)
local dirty = false

local function submit_digit(): ()
    local normalized: { number } = table.create(784, 0.0)
    for i = 1, 784 do
        normalized[i] = (pixels[i] - 0.1307) / 0.3081
    end
    cmd.run("run.eval", { shape = { 1, 1, 28, 28 }, values = normalized })
end

return {
    draw = function(_ctx: UiContext): ()
        if dirty then
            submit_digit()
            dirty = false
        end
        local probs = sources.tensor("probs")
        if probs then
            ui.text_mono(string.format("classes: %d", #probs.values))
        end
    end,
}
```

#### Scores Reply

A panel that needs only the class scores of a batch sends `reply = "scores"`. The run then evaluates the batch without module hooks and publishes one source, `live:eval.reply`. It does not publish `eval.input`, `eval.output`, `eval.probs`, `eval.classification`, or any `eval.<module>.act` source. Thus a batch of 530 MNIST rows sends 25,440 bytes of scores instead of every module activation of every row.

`live:eval.reply` is a `float32` tensor of shape `[R, 2 + K]`, with one row for each evaluated row. Column 0 holds the tag of the request. Column 1 holds the model step, or `-1` before the first step. The last `K` columns hold the log-probabilities from `log_softmax` of the model output. When the output already holds probabilities, these columns hold their logarithm, and a zero probability becomes the logarithm of `1.17549435e-38`, the smallest normal `float32`. The reply result adds `tag` to the summary, and its `sources` list is `["eval.reply"]`.

`tag` is an optional integer from `0` to `16,777,215` (`eval_reply_tag_max`), and it is `0` when absent. `float32` holds each of these integers exactly. A newer request replaces an older request of the same requester that still waits, both in `RunControls` and in the run. Each caller then receives the reply of the newer request, and the tag in column 0 names the request that the reply answers. The model step comes from the run, thus a panel does not compute a step.

`expand` builds the batch from one input of shape `[1, C, H, W]` on the model device. Row 0 is always the input. A scores reply holds at most `4,096` rows (`eval_reply_rows_max`), the largest heatmap extent of the wire, so that `eval.reply` keeps every row, and the run refuses a longer request. The batch also holds at most `4,194,304` values (`eval_input_elements_max`). `fill` is in model input space. Thus `0` is the dataset mean of a normalized model, a gray square as in the occlusion of Zeiler and Fergus, and an empty pixel of the normalized MNIST model is `(0 - 0.1307) / 0.3081`.

| Expansion | Keys | Rows After Row 0 |
|---|---|---|
| `occlude` | `size`, `stride`, `fill` | One row for each square origin, `oy` outer and `ox` inner, from `0` to `H - size` and `W - size` in steps of `stride`, with the square set to `fill` on every channel |
| `affine` | `dx`, `dy`, `angles`, `fill` | One row for each grid point, `dx` outer, `dy` middle, and `angles` inner |

Row 0 of an `affine` batch is the natural input, and it is not a grid point. Each next row rotates the input about its center by the angle in degrees, then translates it by `dx` and `dy` pixels, with two bilinear resamples. Engstrom and others, "Exploring the Landscape of Spatial Robustness" (ICML 2019), Section 5, give the MNIST grid: translations of at most 3 pixels and rotations of at most 30 degrees, with 5, 5 and 31 equally spaced values (775 grid points), and zero fill. The paper does not give the resampling. Thus the resampling follows the authors' reference code, `MadryLab/adversarial_spatial` at commit `a1c9e36` (`resnet.py`, lines 40 to 49). The image is padded by half its size on each side (14 pixels for MNIST, as the code pads 16 for 32), rotated about its center, translated with a separate bilinear resample, and cropped back to its center. Thus content that the rotation moves out of the frame can come back with the translation. A positive angle turns the image counterclockwise as displayed, and a positive `dx` or `dy` moves it right or down, as in that code. Samples outside the padded image take `fill` in both resamples.

The run serves a request at its next checkpoint, and at once while it is paused or finished. A script that calls `caliper.watch(model, optimizer, pace=seconds)` also serves requests while each checkpoint holds. A reply that is stamped after a held cursor does not stall the panel, because an evaluation answers the present model.

This call occludes the digit with a gray square of the dataset mean (`fill = 0`), as the occlusion of Zeiler and Fergus does:

```luau
cmd.run("run.eval", {
    shape = { 1, 1, 28, 28 },
    values = normalized,
    reply = "scores",
    tag = request_tag,
    expand = { occlude = { size = 6, stride = 1, fill = 0 } },
})
```

#### Requests by Key

`key` is an optional name of the requester of a scores request, such as one panel. It is valid only with `reply = "scores"`. It follows the grammar of a view name, `[A-Za-z0-9_][A-Za-z0-9_.-]*`, with at most `52` bytes, so that `eval.reply.<key>` fits the `63` bytes of a view name (`wire_name_max`). A key outside the grammar or the length gets `command.invalid_args`, and so does an empty key. Only a request with no key, or with a null key, is a request without a key.

A key names a requester, not a request. Each panel keeps one fixed key, and the `tag` names each request. Do not put a counter or a tag in the key. The view of each key stays for the run, and a session holds at most `256` views (`wire_max_views`). Thus the run refuses a new key whose view would pass that limit at once with `interpret.refused`, and the message names the limit. When other views take the room while the key waits, the run refuses the key at the checkpoint in the same way, before its forward pass. The views and the waiting requests of the other keys stay as they are. A key whose view name is already another view of the run, such as `eval.reply.act`, the activation of a module named `reply`, also gets `interpret.refused`.

The reply of a keyed request is the view `live:eval.reply.<key>`, with the same columns, tag and step as `live:eval.reply`, and its `sources` list is `["eval.reply.<key>"]`. A newer request replaces only the waiting request of its own key. It never replaces or delays a request of another key. A request without a key is one requester, as before keys, and the full form of `run.eval` is that requester too. Thus two panels of one instrument send two keys, and neither panel replaces the request of the other.

At a checkpoint, the run serves every key that waits, with one evaluation each, in the order in which the keys began to wait. All of these evaluations use the same model state, thus their replies carry the same step, and the panels of one instrument agree on the step. The run publishes the reply views of the checkpoint in one batch after the last forward pass, and it sends the replies after that batch. Serving two keys at one checkpoint costs the two forward passes that two checkpoints cost. At most `256` requests wait in the run (`eval_waiters_max`). At most `64` keys, the requester without a key included, wait in the run or have a request in flight in `RunControls` (`live_interpretations_max`). `RunControls` keeps `64` interpretation requests with their replies, and the other interpretation methods share them. A request past these bounds gets `interpret.busy`.

A blueprint binds the reply of this call as `live:eval.reply.scan`:

```luau
cmd.run("run.eval", {
    shape = { 1, 1, 28, 28 },
    values = normalized,
    reply = "scores",
    key = "scan",
    tag = request_tag,
    expand = { occlude = { size = 6, stride = 1, fill = 0 } },
})
```

### Example Instruments

The built-in MNIST workspace (`examples/mnist/`) ships five blueprint instruments in `examples/mnist/instruments/` backed by versioned pieces in `examples/mnist/pieces/`:

1. **Class Separation** uses `mnist_class_axes@5` for the GPU scene, class handles, and cursor controls. The scene uses `points@1` and `lines@1`. The `mnist_digit_inspector@4` piece shows each digit, its class scores, the confusion matrix, and the metric curves. [MNIST](../examples/mnist.md#class-separation)
2. **Stroke Evidence** (`examples/mnist/instruments/stroke_evidence/stroke_evidence.blueprint.toml`, [MNIST](../examples/mnist.md#stroke-evidence)): Pairs `digit_draw_pad@4` on a 2-D vector surface with `conv_layer_maps@2`, `pool_and_channel_detail@2`, `dense_layer_response@2`, and `stroke_evidence@1` to inspect live activations and occlusion evidence through `run.eval`.
3. **Decision Boundary** (`examples/mnist/instruments/decision_boundary/decision_boundary.blueprint.toml`, [MNIST](../examples/mnist.md#decision-boundary)): Combines two WGSL programs (`probe_digit_bank` and `probe_digit_meta`) with `morph_digit_selector@3` and `morph_boundary_stage@5` to trace class flips across probe digits.
4. **Digit Occlusion** ([MNIST](../examples/mnist.md#digit-occlusion)): Moves an occlusion square over a probe digit and shows the linked class scores through `run.eval`.
5. **Spatial Robustness** ([MNIST](../examples/mnist.md#spatial-robustness)): Moves a translation handle over a probe digit and shows the prediction across nine shifts. It also shows the loss landscape over rotation and shift through `run.eval`.

Additional fixtures under `tests/fixtures/` (`tests/fixtures/signal_gain_explorer/` and `tests/fixtures/mnist_dashboard/`) verify offscreen capture, layout, and runtime checks across Caliper App and Caliper Web. [Instrument Design](../agents/instrument-design.md) explains the design method, reference breakdowns, readability budgets, and UI lint rules for UI pieces.

## Compiled Modules

A UI piece can include compiled WebAssembly modules for irregular CPU-heavy work that neither Luau nor WGSL does well, such as a live UMAP or t-SNE layout, a force-directed graph layout, clustering, nearest-neighbour search, or computational geometry. The script of the piece calls the module like a function, inside its frame, and draws the result. Caliper App runs each module with wasmtime (`48.0.11`, an LTS release), and Caliper Web runs it with the page's own WebAssembly engine. The same `.wasm` file runs in both hosts under one ABI. Compiled modules are part of M20 (`SPC-21`) and run only in first-party pieces.

Model-side work does not need a module. A training script can import scikit-learn, umap-learn or FAISS itself and publish the result, for example a UMAP projection per probe step with `caliper.points`. A module is for work that must answer in the viewer: a layout that continues from its last positions on every frame, a layout that reacts to a drag in the frame of the drag, and work in saved instruments, recordings and Caliper Web pages that have no Python process.

Support is off by default. A build with the CMake option `CALIPER_WITH_WASM_MODULES=ON` downloads the pinned wasmtime C API archive for its platform and checks it against its SHA-256 (`cmake/CaliperWasmtime.cmake`). Any other build refuses a piece that declares modules with `program.ui_modules_unavailable`.

### Module Declaration

A piece declares each module in `piece.toml`, and the file goes into the `modules` folder of the piece:

```toml
[[modules]]
name = "umap"              # Luau name: [a-z][a-z0-9_]*
file = "modules/umap.wasm" # always modules/<name>.wasm
abi = 1
```

The piece hash covers the raw bytes of every module, thus a blueprint pin also pins its modules. A piece with modules also needs `[ui]`. A module file is at most 256 KiB (`piece_module_bytes_max`), which is the limit that Shopify Functions sets for a compiled WebAssembly function. An inline `[[piece]]` in a blueprint cannot carry a module. A blueprint from another source cannot use a piece with modules, because its review card shows only `ui.luau`. Caliper refuses it with `program.ui_modules_foreign` and offers no approval.

### Module ABI

A module is a core WebAssembly module with these properties:
- It imports exactly one item, its memory, as `env.memory`: one unshared 32-bit memory. It imports no function, so it has no clock, file, network, random source or host call.
- It defines no memory of its own. A start function is allowed, such as the one with which `wasm-ld` zeroes `.bss` in an imported memory. It runs when `wasm.open` instantiates the module, under the same guard as a call.
- It exports `caliper_alloc(size: i32) -> i32`, which returns a 16-byte aligned block or 0, and `caliper_free(ptr: i32, size: i32)`.
- Its other function exports take and return only `i32`, `f32` and `f64`, and they can return several values.

Rust builds for `wasm32-unknown-unknown` with `-C link-arg=--import-memory -C link-arg=--max-memory=<bytes>`. C and C++ builds pass the same two flags to `wasm-ld`. The engine features match what browsers ship by default: bulk memory, sign extension, non-trapping conversions, multi-value, mutable globals, reference types and fixed-width SIMD. Caliper App turns threads, 64-bit memory, garbage collection, exceptions, tail calls and relaxed SIMD off, so a module that runs there gives the same results in Caliper Web. Caliper Web cannot turn browser features off, thus a module that uses one of them can load in the page and be refused in Caliper App. Build modules with the default features of the target.

Each host first validates a module with its engine. Then one shared reader (`src/host/ui_piece/ui_wasm_reader.cpp`) checks the rules above and finds the function signatures. A module that breaks a rule is refused at load with `program.ui_module_refused` and a message that names the rule.

### Luau Calls

The global `wasm` exists in builds with module support. Its type definitions load in every build, so a piece with modules type-checks everywhere and a build without support refuses it with `program.ui_modules_unavailable`:

```lua
--!strict
local umap = wasm.open("umap")                 -- the module's handle, the same on every call
umap:call("umap_fit", features, 512, 10, 1)    -- features: a buffer of 512 * 10 f32 values; seed 1
local epoch = umap:call("umap_step", positions, 5, -1, 0, 0) -- positions: 512 * 2 f32, filled in place
```

`wasm.open(name)` instantiates the module on its first call and returns its handle. `handle:call(export, ...)` calls a function export and returns its results as numbers. A number passes as one parameter. An `i32` parameter takes a whole number in the 32-bit signed or unsigned range, and an `i32` result comes back signed. A `buffer` passes as two `i32` parameters, its pointer and its length in bytes. Before the call, Caliper places every buffer in a block from `caliper_alloc` and copies it in. After the call, it copies each block back into its buffer and calls `caliper_free`. Thus every buffer is an in-out argument, and the module never holds a pointer into Caliper's memory. Caliper checks each block against the guest memory before it copies, and again after the call, because the module can grow its memory.

An instance keeps its memory between calls and frames, so a module can keep a graph or a layout. Each piece VM has its own instances, and a new load of the piece starts new ones. A frame that Caliper discards or retries after a guard breach still ran its module calls, thus a module must treat a call as one unit of work, such as one batch of epochs, and not as one frame.

A trap (an unreachable instruction, an out-of-bounds access, a division by zero, a call stack overflow, a failed allocation or a stop) raises a Luau error with the module, the export and the reason, and the error card shows it. The instance is then failed, because its memory can be inconsistent. Every later call on it raises the same error until the piece loads again.

### Module Limits

All modules of one piece share a memory budget equal to the Luau heap limit of the piece (64 MiB). Caliper gives each module an equal share as the maximum of its imported memory, or the maximum that the module declares when it is smaller. A module that needs more than its share at the start is refused. Growth past the maximum fails in the module (`memory.grow` returns -1). `guard_usage` reports the current module memory as `module_memory_bytes`.

A module call runs inside the frame and uses the frame's runaway budget (`piece_ui_runaway_frame_ms`). A call that passes the end of that budget fails with `program.ui_over_time`, like a Luau loop. Caliper App interrupts the call at that time with wasmtime epoch interruption. One watchdog thread increments the epoch only when a call passes its deadline or the piece is stopped, and each instance checks its own deadline, so the stop of one piece never stops another. Caliper Web cannot interrupt a call on the page's main thread. It reports the error after the call returns, and only the browser's unresponsive-page prompt stops a module that never returns, as for a C callback (M29). A one-time setup call must therefore fit in the budget, or split its work over frames. The stack depth of a module is the engine's own limit and can differ between Caliper App and Caliper Web.

On macOS, wasmtime turns a guest fault into a trap through Mach exception ports, which see the fault before any signal handler, so the crash guard and wasmtime do not interfere in either order of installation. On Linux, a signal handler that another component installs after wasmtime (the crash guard, a test framework or a sanitizer) sees a guest fault first and does not pass it on. Thus Caliper App on Linux turns off signal-based traps, and wasmtime uses explicit bounds checks and trap calls there. On Windows, wasmtime uses a vectored exception handler, which runs before the structured exception handling of the crash guard. The Windows build is not tested yet.

## Sandbox and Resource Limits

Every UI piece runs inside an isolated Luau VM with strict capability removal, bounded memory, bounded steps, and a frame watchdog. Dear ImGui stack recovery catches every fault inside the panel boundary. A broken, infinite-loop, or memory-heavy script never aborts or freezes Caliper App or Caliper Web.

### Capability Isolation

Each UI piece VM exposes zero filesystem, network, subprocess, environment, or OS access. At VM creation, the runtime opens only the eight pure standard libraries (`base`, `math`, `string`, `table`, `utf8`, `bit32`, `vector`, and `buffer`). It omits `os`, `debug`, `coroutine`, `io`, `package`, and `require` completely.

Before sandbox seal, the runtime strips `print`, `getfenv`, `setfenv`, `gcinfo`, and `newproxy` from the global table. It installs the read-only Caliper v1 modules (`ui`, `plot`, `canvas`, `scene`, `theme`, `state`, `params`, `sources`, `cursor`, `picks`, `anim`, and `cmd`), and `wasm` in builds with [compiled modules](#compiled-modules). It also loads the six host-loaded furniture modules (`axis`, `colorbar`, `legend`, `class_bars`, `tensor_view`, and `state_typed`). Next, it calls `deep_freeze_table` and `luaL_sandbox(L)` to freeze all shared library tables and metatables. Each script runs in an isolated thread environment created with `luaL_sandboxthread(L)`, thus script globals never leak between panels.

### Stack Recovery and Error Card

A Luau error inside a widget or layout callback stops `draw(ctx)` while Dear ImGui or ImPlot scopes stay open. Unclosed windows, child regions, groups, tables, IDs, styles, or plots corrupt later frames or trip Dear ImGui assertions.

Before `draw(ctx)` runs, `UiCheckpoint` records every active Dear ImGui and ImPlot stack depth and draw-list cursor. The runtime also tracks active scopes across `ui.row`, `ui.column`, `ui.group`, `ui.indent`, `ui.scroll`, `ui.area`, `ui.begin_table`, `ui.begin_tab_bar`, `ui.begin_tab_item`, `canvas.begin`, `canvas.reserve`, `plot.begin`, and `scene.begin`. On any runtime error or runaway guard breach, `UiCheckpoint`, `VectorSurface::unwind`, and `ImDrawList` cursor rollback discard partial draw output and restore all scopes.

Runaway guards (`program.ui_over_memory`, `program.ui_over_steps`, `program.ui_over_time`, and `program.ui_over_limits`) use the same recovery sequence. `UiPanelHost` unwinds the failed attempt and displays the last good frame. It runs full Luau garbage collection, then retries `draw(ctx)` once on the next frame. If that retry trips a guard, `UiPanelHost` shows the Sternbild error card. Without a cached frame, `UiPanelHost` collects and retries once in the current frame before it shows an error card.

Source reads, command arrays, and vector operations use cumulative counts for each frame. A breach refuses the frame instead of a partial result. A Luau `pcall` cannot suppress a guard breach.

The error card uses a `plate` fill and a 1 px `status_error` border inside the panel rectangle. Its title uses `error_text` to show the refusal code and 1-based line number, followed by a wrapped plain-text message. Adjacent panels and Caliper App chrome keep normal frame cadence.

### Frame Quality Rule and Slow-Frame Mark

The `16.0 ms` frame budget (`kQualityFrameMs` and `[ui].frame_ms`) acts as a quality rule in `blueprint.check`, not a runtime abort. During live execution, the runtime watchdog enforces the `100.0 ms` runaway guard (`kRunawayFrameMs`). A panel between `16.0 ms` and `100.0 ms` draws normally and shows a Sternbild slow-frame mark in its top-right corner. The mark draws over panel content with a `plate` fill, a 1 px `warning` border, and `warning` monospace `"Slow N ms"`.

In `blueprint.check`, a panel that exceeds its quality frame budget (`16.0 ms` or declared `[ui].frame_ms`) emits `piece.ui_lint_slow_frame` in `lint`. It stays out of `runtime_errors` while below `100.0 ms`. Only a frame over `100.0 ms` emits `program.ui_over_time` in `runtime_errors`.

### Guard Telemetry and Soak Verification

`blueprint.check` collects four post-GC heap samples, 20 frames apart. The first interval supplies warmup. Sustained growth above 2 KiB emits `piece.ui_lint_heap_growth`. This bounded check does not replace the longer soak test.

The checker reports `peak_heap_bytes`, `heap_growth_bytes`, and `guard_usage` for each panel and for the full blueprint. Each entry in `guard_usage` gives `used`, `limit`, and `ratio` across all 28 runtime guards. The core guard keys cover `memory_bytes`, `source_bytes`, `steps`, `widgets`, `canvas_primitives`, `vector_primitives`, `vector_path_points`, `vector_subpaths`, `vector_transform_depth`, and `plot_points`. The remaining keys cover `heatmap_cells`, `image_pixels`, `scene_points`, `scene_views`, `tensor_values`, `table_rows`, `resource_elements`, `commands`, `cmd_array_values`, and `cmd_buffer_bytes`.

`heap_growth_bytes` compares live Luau allocations after full collection. `peak_heap_bytes` and the memory guard include reserved allocator pages. Free slots in those pages do not count as live heap growth.

The memory guard also counts resident source textures and shared GPU masks, including mask rollback buffers and snapshots. A rejected source frame restores the previous mask state.

The merged features add `anim_channels`, `area_depth`, `source_texture_side`, `source_texture_texels`, `source_scene_points`, `gesture_path_points`, `recorded_path_points`, and `gesture_lasso_vertices`. Animation telemetry reports retained channels against the LRU capacity. Area, source-view, and path refusals use guard recovery and report the attempted size. `UiPanelHost` retains the highest use across both attempts in a frame.

The last good frame includes child windows from `ui.area`, scroll regions, and tables. The CPU fallback for source images shares the large-image texture pool. The pool pins textures until a replacement frame succeeds. GPU source textures use two cache banks to preserve the last good frame during a failed attempt.

Scene views also retain separate color targets for tentative frames. Texture leases keep cached targets alive after viewport eviction. A persistent error clears the saved frame before texture release. The texture retirement owner survives panel closure until the renderer releases uploaded textures.

The nightly soak test (`caliper_ui_soak_tests`, `tests/ui_piece/test_ui_soak.cpp`) draws 2,000 frames after warmup for eleven MNIST cases. It covers `conv_layer_maps`, `dense_layer_response`, `digit_draw_pad`, `mnist_class_axes`, `mnist_digit_inspector`, `morph_boundary_stage`, `morph_digit_selector`, and `pool_and_channel_detail`. It also covers `digit_occlusion`, `mnist_probe_scores`, and `spatial_robustness`.

The test checks for drawing errors and error cards. It allows up to 2 KiB of post-GC heap span and up to 2 KiB of growth from warmup or frame 500. It also requires peak heap to stay below `caliper_ui::limits::kMemoryBytesMax`. Acceptance tests in `caliper_ui_tests` and the three Blueprint Runtime GPU shards verify a `256x256` map and a `100,000`-point `scene.points` call with zero refusal. Those three shards are `caliper_blueprint_runtime_gpu`, `caliper_blueprint_runtime_gpu_gallery`, and `caliper_blueprint_runtime_gpu_exemplars`.

### Foreign Piece Review Card

A blueprint from outside the workspace carries `provenance.foreign = true`. Until `provenance.reviewed` holds the piece hash for `program:<id>`, neither Caliper App nor Caliper Web executes its `ui.luau` script.

In Caliper App, `UiPanelHost` draws a Sternbild foreign piece review card inside the panel rectangle. The card shows the piece pin, origin, content hash, active limits, and a source preview of `ui.luau`. When a person clicks `Approve piece`, `Session::approve_foreign_piece` writes the piece target and hash into `provenance.reviewed` as an undoable edit.

No agent, MCP tool, or API caller can approve a foreign piece because `provenance.approve` accepts only the UI origin. Offscreen `panel.render` frames omit the approval button. In Caliper Web, `panel.data` strips `ui.luau` source while the piece stays in review, and the page shows a read-only review notice.

### Resource Limits

The table below lists measured UI guards, documented runtime ceilings, and limits that still need paired calibration. The benchmark suite runs `caliper_ui_bench` (`tests/ui_piece/bench_ui_guards.cpp`), `caliper_ui_gpu_bench` (`tests/ui_piece/bench_ui_gpu.cpp`), and the Emscripten `6.0.13` binary `caliper-ui-bench.cjs`. Each benchmark finds the count where one panel needs `100 ms` per frame.

The original runs use Mac `arm64` Release and WebAssembly `wasm32`. Their load ranges were `3.59-4.82` and `3.28-3.51`, with `3.60` for Metal. The seven updated measurements use the quiet calibration below. A calibrated guard takes the lower measured count, or a tighter memory or GPU cache ceiling when one applies. The registry marks uncalibrated caps and visual quality thresholds as estimates.

| Guard | Chosen Limit | Mac `100 ms` Benchmark | WASM `100 ms` Benchmark | Enforcement and Ceiling Source |
|---|---:|---:|---:|---|
| `ui.luau` source size (`kSourceBytesMax`) | `262,144 B` (`256 KiB`) | `372,736 B` (`97.75 ms`) | `352,256 B` (`98.62 ms`) | Refused at load and `piece.check` (`piece_ui_source_max`) |
| `piece.toml` manifest size (`kManifestBytes`) | `262,144 B` (`256 KiB`) | N/A | N/A | Refused at load and `piece.check` (`piece_manifest_max_bytes`) |
| Quality frame budget (`kQualityFrameMs`) | `16.0 ms` (`4.0 ms` default) | N/A | N/A | `blueprint.check` lint `piece.ui_lint_slow_frame` and runtime slow-frame mark (`piece_limits::kFrameMsMax`) |
| Runaway frame watchdog (`kRunawayFrameMs`) | `100.0 ms` | `100.0 ms` | `100.0 ms` | Monotonic clock check at interrupt safepoints (`piece_ui_runaway_frame_ms`) |
| Baseline empty sandboxed VM heap | `257,280 B` Mac / `248,336 B` WASM | `257,280 B` | `248,336 B` | Measured on Luau `0.748` with 8 safe libraries and `luaL_sandbox` |
| Per-VM heap guard (`kMemoryBytesMax`) | `67,108,864 B` (`64 MiB`) | `> 128 MiB` (`16.25 ms` GC) | `> 128 MiB` (`11.53 ms` GC) | Custom `lua_Alloc` (`LUA_ERRMEM`), clamped to fit 4 panels inside the `2,048 MiB` WASM heap (`piece_ui_memory_bytes_max`) |
| Safepoint step guard (`kStepsMax`) | `16,000,000` steps | `30,175,002` (`97.83 ms`) | `18,400,002` (`98.68 ms`) | `lua_callbacks::interrupt` when `gc < 0`, latched against `pcall` (`piece_ui_steps_max`) |
| Widget guard (`kWidgetsMax`) | `262,144` widgets | `512,000` (`99.72 ms`) | `294,912` (`98.37 ms`) | Counter checked on every `ui.*` call (`piece_ui_widgets_max`) |
| Canvas primitive guard (`kCanvasPrimitivesMax`) | `200,000` primitives | `290,816` (`96.79 ms`) | `221,184` (`99.74 ms`) | Counter checked on `canvas.*`, `plot.draw_*`, and `scene.draw_*` (`piece_ui_canvas_primitives_max`) |
| Vector primitive guard (`kVectorPrimitivesMax`) | `200,000` primitives | `319,488` (`98.65 ms`) | `243,712` (`96.75 ms`) | Counter checked in `VectorSurface` (`piece_ui_vector_primitives_max`) |
| Path point guard (`kVectorPathPointsMax`) | `524,288` points | `786,432` (`99.76 ms`) | `581,632` (`98.94 ms`) | Counter checked on flattened vertices (`piece_ui_vector_path_points_max`) |
| Vector subpath guard (`kVectorSubpathsMax`) | `3,072` subpaths | `3,456` (`98.45 ms`) | `3,136` (`97.74 ms`) | Counter checked on contour starts (`piece_ui_vector_subpaths_max`) |
| Transform depth guard (`kVectorTransformDepthMax`) | `16,384` levels | `303,104` (`97.09 ms`) | `194,560` (`93.45 ms`) | Clamped below `LUAI_MAXCALLS = 20,000` (`piece_ui_vector_transform_depth_max`) |
| Plot point guard (`kPlotPointsMax`) | `1,048,576` points | `> 4,194,304` (`68.50 ms`) | `1,048,576` (`24.78 ms`) | Clamped by 32-bit WASM vertex buffer budget (`piece_ui_plot_points_max`) |
| Heatmap cell guard (`kHeatmapCellsMax`) | `1,048,576` cells | `> 4,194,304` (`40.09 ms`, `256x256` `0.65 ms` CPU / `1.84 ms` Metal) | `1,048,576` (`17.53 ms`, `256x256` `1.30 ms`) | Counter checked across `plot.heatmap` (`piece_ui_heatmap_cells_max`) |
| Image pixel guard (`kImagePixelsMax`) | `1,048,576` pixels | `> 8,388,608` (`43.52 ms`, `256x256` `0.39 ms` CPU / `1.23 ms` Metal) | `> 2,097,152` (`17.04 ms`, `256x256` `1.12 ms`) | Texture upload pool above `16,384` px (`piece_ui_image_pixels_max`) |
| Scene vertex guard (`kScenePointsMax`) | `1,048,576` vertices | `2,097,152` (`68.17 ms`, `100k` `3.15 ms` CPU / `2.36 ms` Metal) | `1,048,576` (`47.00 ms`, `100k` `4.44 ms`) | Counter checked across `scene.points` and `scene.lines` (`piece_ui_scene_points_max`) |
| Scene viewport guard (`kSceneViewsMax`) | `32` viewports | `32` Metal GPU (`0.91 ms`) | `> 2,048` CPU (`4.12 ms`) | Clamped to `UiSceneHost::kMaxCachedViewports = 32` (`piece_ui_scene_views_max`) |
| Tensor value guard (`kTensorValuesMax`) | `1,048,576` values | `> 4,194,304` (`16.64 ms`) | `> 2,097,152` (`13.45 ms`) | Clamped to `64 MiB` VM heap (`piece_ui_tensor_values_max`) |
| Table row guard (`kTableRowsMax`) | `262,144` rows | `802,816` (`98.92 ms`) | `581,632` (`99.67 ms`) | Clamped to `64 MiB` VM heap (`piece_ui_table_rows_max`) |
| Resource element guard (`kResourceElementsMax`) | `131,072` elements | `413,696` (`97.16 ms`) | `260,096` (`92.24 ms`) | Clamped to `64 MiB` VM heap (`piece_ui_resource_elements_max`) |
| Commands per frame (`kCommandsPerFrameMax`) | `256` commands | `720,896` (`98.40 ms`) | `454,656` (`96.42 ms`) | Clamped to one quarter of `CommandQueue` capacity `1,024` (`piece_ui_commands_per_frame_max`) |
| Command flat array guard (`kCmdArrayValuesMax`) | `262,144` numbers | `> 4,194,304` (`51.93 ms`) | `> 2,097,152` (`45.18 ms`) | Clamped to `64 MiB` VM heap and JSON cost (`piece_ui_cmd_array_values_max`) |
| Command binary buffer guard (`kCmdBufferBytesMax`) | `16,777,216 B` (`16 MiB`) | `3x512x512` (`0.285 ms`, `213 B` journal) | `16 MiB` (`4,194,304` `f32`) | Matches `eval_input_elements_max` and binary `Section` cap (`piece_ui_cmd_buffer_bytes_max`) |
| Input text byte cap (`kInputTextBytesMax`) | `4,096 B` (`4 KiB`) | N/A | N/A | Checked in `ui.input_text` and string `state.set` (`piece_ui_input_text_bytes_max`) |
| Table column cap (`kTableColumnsMax`) | `256` columns | N/A | N/A | Checked in `ui.begin_table` (`piece_ui_table_columns_max`) |
| Choice item cap (`kChoiceItemsMax`) | `1,024` items | N/A | N/A | Checked in `ui.combo`, `ui.segmented`, and `ui.tabs` (`piece_ui_choice_items_max`) |
| Batch triangle chunk (`kVectorBatchTrianglesMax`) | `16,384` triangles | N/A | N/A | Bounds chunks below 16-bit `ImDrawIdx` limit `65,535` (`piece_ui_vector_batch_triangles_max`) |
| Luau C stack limit | `8,000` slots | N/A | N/A | Luau `0.748` (`LUAI_MAXCSTACK`) |
| Luau call depth limit | `20,000` frames | N/A | N/A | Luau `0.748` (`LUAI_MAXCALLS`) |
| C call and pattern depth | `200` frames | N/A | N/A | Luau `0.748` (`LUAI_MAXCCALLS`) |
| String pattern capture count | `32` captures | N/A | N/A | Luau `0.748` (`LUA_MAXCAPTURES`) |
| Bytecode registers, upvalues, locals | `255` / `200` / `200` | N/A | N/A | Luau `0.748` (`BytecodeBuilder.h`) |
| Parser recursion limit | `1,000` levels | N/A | N/A | Luau `0.748` (`FInt::LuauRecursionLimit`) |
| Type-solver constraint and recursion limits | `1,000` / `500` | N/A | N/A | Luau `0.748` (`ConstraintSolver.cpp`) |
| Type normalizer fuel | `3,000` units | N/A | N/A | Luau `0.748` (`Normalize.cpp`) |
| Host animation channel cap | `262,144` channels | `507,904` (`98.75 ms`) | `405,504` (`99.21 ms`) | LRU eviction at the lower measured count, rounded down to a power of two (`piece_ui_anim_channels_max`) |
| Area depth cap | `32` levels | `32` (`0.04 ms`) | `32` (`0.19 ms`) | Both builds reach `kMaxLayoutDepth` before `100 ms` (`piece_ui_area_depth_max`) |
| Source texture side cap | `8,192` texels | `8,192` (`0.02 ms`, CPU) | `8,192` (`0.03 ms`, CPU) | Estimate at the WebGPU dimension ceiling. GPU transfer and draw costs remain unmeasured (`piece_ui_source_texture_side_max`) |
| Source texture texel cap | `16,777,216` texels | `16,777,216` (`25.11 ms`, CPU) | `16,777,216` (`29.90 ms`, CPU) | Estimate at the published texture ceiling. GPU transfer and draw costs remain unmeasured (`piece_ui_source_texture_texels_max`) |
| Source scene batch vertex cap | `4,194,304` vertices | `4,194,304` (`0.01 ms`, VM) | `4,194,304` (`0.02 ms`, VM) | Estimate at the storage ceiling. Only VM validation and dispatch were measured (`piece_ui_source_scene_points_max`) |
| Lasso polygon vertex cap | `32,768` vertices | `62,464` (`99.42 ms`) | `46,080` (`99.62 ms`) | Even-odd selection for `1,024` marks. Complete panel and GPU costs remain estimates (`piece_ui_gesture_lasso_vertices_max`) |

The paired calibration uses the native arm64 benchmark and the wasm32 benchmark under Node. The `QUIET` gate excludes other heavy jobs. The one-minute load spans `6.16-6.96` on Mac and `5.10-6.16` for WebAssembly. Each source in `registry/limits.toml` records its own load range and workload. The area, texture, and source-scene tests reach their API or storage ceilings before `100 ms`. These counts identify ceilings, not measured `100 ms` crossings.

Gesture-path decode and projection reach `6,422,528` points on Mac (`99.44 ms`) and `4,718,592` on WebAssembly (`99.03 ms`). The shared path guard stays at `524,288` because polygon fill and stroke reach the budget first. Source texture and source-scene caps remain estimates because the benchmark omits GPU costs. Source-scene measurements also omit host conversion. Lasso measurements cover the selection kernel for `1,024` marks, but complete panel frames and GPU selection remain unmeasured. Lasso cost also scales with mark count.

Inside the `64 MiB` guard, `UiVm` paces incremental Luau GC and reclaims unreachable tables before large `sources.*` allocations and across frame boundaries. On a guard breach, `UiPanelHost` runs a full GC pass before retry.

## Type-Check Step

The Luau static type checker plays the same load-time validation role for `ui.luau` that Naga (`tools/shaders/caliper-wgsl/`) plays for WGSL. No `ui.luau` file compiles to bytecode or runs in a VM until static analysis succeeds with zero errors. Both `piece.check` and blueprint panel load invoke this same checker so authors and agents receive immediate diagnostics.

The checker runs `Luau::Frontend` with `Luau::SolverMode::New` and `Luau::Mode::Strict` completely in memory. A custom `FileResolver` serves only `"ui.luau"` from `readSource` and returns `std::nullopt` from `resolveModule`, which forbids every `require` import. A custom `ConfigResolver` forces `Luau::Mode::Strict` unconditionally regardless of workspace configuration files.

Two AST pre-checks run before type analysis starts. First, the checker rejects `--!nocheck` and `--!nonstrict` hotcomment overrides so no script weakens strict mode. Second, it walks the parsed AST and rejects user-defined `type function` declarations (`AstStatTypeFunction`). Upstream `DebugLuauTypeFunctionRuntimeHeapLimit` defaults to `0`, and user type functions execute arbitrary code at check time.

Before it freezes `globalTypes`, the checker removes all forbidden globals (`os`, `debug`, `coroutine`, `require`, `print`, `getfenv`, `setfenv`, `gcinfo`, and `newproxy`) from `frontend.globals.globalScope`. It then loads the embedded `.d.luau` declarations for `UiContext`, `AreaOpts`, `CoordSpace`, `MarkKey`, `DragOpts`, `DragState`, `BrushOpts`, `LassoOpts`, `RegionGestureState`, `CursorInfo`, `CursorSetOpts`, `AnimCurve`, `AnimOpts`, `CanvasRect`, `CanvasInput`, `CanvasLocalPointer`, `FillOpts`, `StrokeOpts`, and `CanvasTextOpts`. It also loads `ImageInput`, `SceneOpts`, `ScenePointsOpts`, `SceneLinesOpts`, `SceneInput`, `PlotLimits`, and every v1 module. It also loads strict `read`-qualified declarations for `axis`, `colorbar`, `legend`, `class_bars`, `tensor_view`, and `state_typed`. Every diagnostic maps into a `Verdict` with 1-based line, 1-based column, and plain message for `piece.check` and the panel error card. Only a clean check proceeds to bytecode compilation through `Luau::compileOrThrow`.

```text
Registered UI piece refusal, lint, and runtime codes (registry/codes.toml):
  piece.ui_parse_error      Luau syntax/compile error, source over 256 KiB, or rejected directive / type function
  piece.ui_type_error       Strict Luau type-check diagnostic with 1-based line and column
  piece.ui_lint_slow_frame  Panel or control frame exceeded its quality budget (16.0 ms or [ui].frame_ms) in blueprint.check
  program.ui_error          Runtime Luau error or missing draw export caught by UiCheckpoint
  program.ui_over_memory    VM allocation exceeded the 64 MiB heap guard (LUA_ERRMEM)
  program.ui_over_steps     Frame exceeded the 16,000,000-step safepoint guard
  program.ui_over_time      Frame exceeded the 100.0 ms runaway watchdog guard
  program.ui_over_limits    Frame exceeded a measured per-frame resource guard (widgets, plot/heatmap/image/canvas/vector/scene/source/command/buffer)
```

## Offscreen Gesture Replay and Gallery

`blueprint.check` accepts an optional `gestures` array that replays pointer, wheel, and keyboard actions offscreen without a window. The replay engine clones the live `ValueStore` and `StepHistory` and runs an isolated `BlueprintRuntime` instance. As a result, `state.set`, `picks.select`, and `cursor.*` writes propagate across panels in the same frame and never mutate the open session.

`expect_linked_change` checks each dependent companion `ui.area`, including when a sibling panel also changes. Replay excludes current and previous writer bounds where those areas cover the companion view. Area draw order determines which views cover others. Each affected companion area must change pixels in every changed input frame. An unrelated animation, a delayed update, or control movement alone cannot satisfy the check.

Replay records state, pick, cursor, parameter, and source reads inside each area. Static analysis also follows local values that a callback uses for a unique literal area name. Earlier reads do not apply to unrelated areas. Replay retains dependencies while the area ID remains present, which covers cached inputs. For repeated area names, dynamic area names, or computed dependencies, read linked inputs inside the area.

### Size and Data Probes

`blueprint.check` accepts `check_sizes: true` for 960×600 and 1440×900, or an explicit `sizes` array of width-height pairs. Each dimension must fit the existing viewport limits. At most four pairs are accepted.

`check_bad_data: true` adds empty, NaN, constant, and oversized source probes at each selected size. The checker replaces resolved slots in an isolated copy. Tensor probes preserve shape when possible. Oversized probes represent truncated input. Tensor payloads reach the script-copy limit with complete rows, and all slots set the truncation flag.

The `checks` array contains the images and telemetry for each size and fixture. Expected empty and NaN inputs remain in those reports. Runtime errors and layout faults also enter the aggregate result and prevent reveal. Gesture replay uses real data at each selected size.

The `piece.ui_lint_slow_frame` warning identifies the panel or control, the measured phase, and the time and quality budget. A panel warning reports the slowest successful settle or gesture frame that exceeded its budget. Reduce the work in each frame or move it into a program. The warning does not prevent reveal.

The [Custom Interface Call Card](../reference/ui-call-card.md) lists every public declaration. [Instrument Design](../agents/instrument-design.md) defines the method and static token and gesture rules.

### Gesture Step Schema

Each entry in `gestures` names an operation in `op` and optional target, button, wheel, key, frame, and `dt` fields. Caliper accepts at most 64 steps per call (`blueprint_check_gestures_max` in `registry/limits.toml`). It clamps `frames` to `[1, 32]` for `drag` and `wait` (`blueprint_check_gesture_drag_frames_max`) and to `[1, 240]` for `settle` (`blueprint_check_gesture_settle_frames_max`). Caliper also clamps `dt` to `[0.001, 1.0]` seconds.

| Field | Type | Purpose |
|---|---|---|
| `op` | `string` | Action kind: `move`, `down`, `up`, `click`, `drag`, `wheel`, `key`, `wait`, or `settle` |
| `x`, `y`, `x2`, `y2` | `number` | Window pixel coordinates for start and drag end points |
| `panel` | `string` | Panel or control identifier for fractional target coordinates |
| `fx`, `fy`, `fx2`, `fy2` | `number` | Fractional `[0.0, 1.0]` coordinates inside the content rectangle of the target panel |
| `button` | `integer` | Mouse button index: `0` left (default), `1` right, or `2` middle |
| `wheel_x`, `wheel_y` | `number` | Horizontal and vertical scroll deltas for `wheel` |
| `key` | `string` | Key name for `key` (for example `Escape`, `Space`, `LeftArrow`, `RightArrow`, or `Return`) |
| `frames` | `integer` | Interpolated frames for `drag` (default `4`), idle frames for `wait` (default `1`), or maximum settle frames for `settle` (default `60`) |
| `dt` | `number` | Frame delta time in seconds (default `1/60`, clamped to `[0.001, 1.0]`) |
| `expect_linked_change` | `boolean` | When `true`, requires a link write and a pixel change in a sibling panel on the same frame |

Before a `down`, `click`, `drag`, or `wheel` step runs at a new pointer location, `BlueprintOffscreen` injects one hover frame. This pre-hover frame populates hit caches from the previous frame inside `VectorSurface` and embedded `UiSceneHost` views. After a release on `up`, `click`, or `drag`, the runner steps up to three extra frames while any GPU pick readback stays in flight.

### Same-Frame Link Verification

When `gestures` is present, `blueprint.check` returns a `replay` array with one entry per step. Each entry holds `step`, `op`, `png_base64`, `changed_panels`, `mutated_links`, `linked_changed`, and `anim_settled`. When callers omit `gestures`, `replay` is empty `[]`. Through Caliper MCP, `src/builder/mcp/tools.cpp` extracts each `png_base64` entry into a separate image block and strips base64 payloads from `structuredContent`.

On every rendered frame inside a step, the checker diffs `ValueStore` versions, key-space versions, `StepHistory` cursor state, and per-panel RGBA pixels. It builds a static dependency map per panel from declarative references, source history chains, shared key spaces, and program parameters. For UI panels, `analyze_ui_piece` collects AST reads of `state.get`, `picks.selection`, `picks.hovered`, `picks.version`, `cursor.get`, and active `key_spaces_used`. If a step mutates a link or key space that a sibling reads and zero siblings change pixels, `linked_changed` becomes `false`. The checker then appends `blueprint.lint_broken_link` to `lint` and sets `ok` to `false`. When `expect_linked_change` is `true`, the checker also emits `blueprint.lint_broken_link` if no link write occurs.

### Reference Gallery

The `tests/gallery/` folder stores reference PNG files at `960x600` and a manifest (`tests/gallery/manifest.json`) for visual regression checks. It holds baseline captures of the five MNIST exemplars (`exemplars/class_separation.png`, `exemplars/stroke_evidence.png`, `exemplars/decision_boundary.png`, `exemplars/digit_occlusion.png`, and `exemplars/spatial_robustness.png`) seeded from synthetic probe tensors. It holds a two-panel drag showcase (`gesture_replay/gesture_replay.blueprint.toml`), its scripted drag sequence (`gesture_replay/gestures.json`), and its `before.png` and `after.png` captures. For host motion, `tests/gallery/motion/` holds `motion.blueprint.toml`, `pieces/motion_tiles/1/`, `gestures.json`, `mid_flight.png`, and `settled.png`. It also holds `unified_drawing/unified_drawing.blueprint.toml` (`reference.png`) and `host_gestures/host_gestures.blueprint.toml` (`baseline.png`, `path_drag.png`, `plot_brush.png`, and `scene_lasso.png`). It also holds `linked_picks/linked_picks.blueprint.toml`, its hover replay (`linked_picks/gestures.json`), and its `baseline.png` and `hovered.png` captures.

Four bad-data furniture fixtures under `tests/gallery/furniture/` cover empty, NaN, constant, and oversized data at `960x600`.

Three GPU shards render every gallery target and compare pixels against stored references: `caliper_blueprint_runtime_gpu`, `caliper_blueprint_runtime_gpu_gallery`, and `caliper_blueprint_runtime_gpu_exemplars`. Their test files are in `src/host/blueprint_runtime/tests/`. `tests/gallery/source_views/` adds `activation_1024.png` for a `1024x1024` activation tensor and `points_1m.png` for a `1,000,000`-point manifold in 3-D. The functional tests check peak Luau heap below `2 MiB` during range and camera changes. They impose no wall-clock speed limit. Each check requires pixel differences at or below `0.5%`.

Furniture gallery checks also verify zero runtime errors, zero clipped text, zero text overlap, and PNG sizes below `150 KiB`. To update reference images after an intentional visual change, run all three shards with `CALIPER_TEST_UPDATE_GALLERY=1`:

```sh
CALIPER_TEST_UPDATE_GALLERY=1 ctest --test-dir cmake-build-release -R '^caliper_blueprint_runtime_gpu(_gallery|_exemplars)?$'
```

Run the optional source-view benchmarks on an idle machine:

```sh
cmake-build-release/src/host/blueprint_runtime/caliper_blueprint_runtime_tests --no-skip --test-case="gallery source benchmark:*"
```

Each benchmark measures 60 frames after four warm-up frames. It reports the median and 95th percentile against the 16.67 ms display period. These measurements describe the local machine. CTest skips both benchmark cases.

Gallery PNG files stay below `200 KiB`. The `unified_drawing` and `linked_picks` captures stay below `150 KiB`.

## Native and WebAssembly Builds

Two internal C++17 static libraries separate headless script validation from Dear ImGui, ImPlot, and graphics backends. This split preserves the dependency graph in [Code Conventions](code-conventions.md#module-boundaries-and-include-rules). Pure CPU unit tests thus run on macOS and Windows with no window or GPU.

1. **Headless Luau core target:** Links `Luau.Ast`, `Luau.Bytecode`, `Luau.Compiler`, `Luau.Config`, `Luau.Analysis`, and `Luau.VM` with zero Dear ImGui, GLFW, Metal, Vulkan, or LibTorch dependencies. It implements strict type checks, AST guards, bytecode compilation, the sandboxed VM, custom allocator limits, interrupt step budgets, and the frame watchdog. Headless validation in `src/builder/` and CPU unit tests link only this target.
2. **Shared UI binding target:** Links the headless Luau core target, Dear ImGui, ImPlot, and `sternbild::tokens`. It provides the v1 `ui`, `plot`, `canvas`, `scene`, `theme`, `state`, `params`, `sources`, `cursor`, `picks`, and `cmd` C++ bindings. It also supplies `UiCheckpoint` stack recovery and the Sternbild error card. Native `caliper_blueprint_runtime` (`src/host/blueprint_runtime/`) and Emscripten `web/wasm/` (`caliper-views.wasm`) both link this single target.

Caliper JS runs the exact same C++ Luau runtime and ImGui/ImPlot bindings with zero JavaScript widget reimplementation. `web/wasm/` (`caliper-views.wasm`, pinned to Emscripten `6.0.13` in `web/wasm/emscripten-version.txt`) already compiles Dear ImGui, ImPlot, embedded Sternbild fonts (`web/wasm/src/fonts.cpp`), `web/wasm/src/web_input.cpp`, `src/host/ui/sternbild_theme.cpp`, and `src/host/renderer/webgpu_renderer.cpp`. In `blueprint.html` (`web/src/blueprint/`), each `primitive = "ui"` panel mounts a WebAssembly surface over its layout rectangle beside scene piece views (`web/src/blueprint/programs.ts`). When `navigator.gpu` is absent, the Canvas 2D fallback displays a clear WebGPU-required state notice inside the panel rectangle.

Emscripten builds require native WebAssembly exceptions across Luau and every C++ binding unit. `Luau.VM`, `Luau.Compiler`, `Luau.Analysis`, and the binding library in `web/wasm/CMakeLists.txt` compile and link with `-fwasm-exceptions`. With `-fwasm-exceptions`, `luaL_error`, `LUA_ERRMEM`, and `Luau::ParseError` unwind cleanly and run C++ RAII destructors (such as `UiCheckpoint`) without WebAssembly module aborts.

Panel style rules in `web/wasm/` keep blueprint mounts distinct from standalone `<caliper-view>` cards. Standalone live-view embeds call `apply_page_style()` (`web/wasm/src/page_style.cpp`), which paints `kPlate` over window and plot backgrounds for web cards. Blueprint UI mounts skip standalone card overrides and use Sternbild `ground` style (`sternbild::apply_style()` in `src/host/ui/sternbild_theme.h`) so Caliper JS matches Caliper App.

## Pinned Luau Version and License

Caliper pins one immutable Luau release through a shared `FetchContent` helper in `cmake/Dependencies.cmake`. The root native build and `web/wasm/CMakeLists.txt` (via `CALIPER_DEPENDENCIES_DECLARATIONS_ONLY=ON`) consume that same pin and tarball hash. Native and WebAssembly builds thus execute identical bytecode and type-solver semantics.

| Property | Pinned Value |
|---|---|
| Upstream Project | Luau (`luau-lang/luau`) |
| Version and Git Tag | `0.748` |
| Commit SHA | `3d91c9d5c280c95bfc4be63aac46012cf861d394` |
| Tarball SHA-256 | `810b13d1480a7a2efa66fe356d7e551d2ba3548823a69a4df5a6597f2beb35e5` |
| CMake Integration | `cmake/Dependencies.cmake` (`FetchContent` with `URL_HASH SHA256=...`) |
| Build Flags | `LUAU_BUILD_CLI=OFF`, `LUAU_BUILD_TESTS=OFF`, `LUAU_BUILD_WEB=OFF`, `LUAU_WERROR=OFF`, `LUAU_EXTERN_C=OFF` |
| License | MIT License (`Copyright (c) 2019-2026 Roblox Corporation; Copyright (c) 1994-2019 Lua.org, PUC-Rio`) |

The MIT License permits static use inside native Caliper App binaries and `caliper-views.wasm`. It is fully compatible with Caliper's Apache License 2.0.

## Panel and Control Library Mapping

Saved blueprints keep their eight frozen declarative `[[panel]]` primitives ([Panel Primitive Addition](panel-primitive-addition.md)) and three active `[[control]]` kinds ([Control Kind Addition](control-kind-addition.md)). Built-in stock Luau pieces under `src/builder/programs/library/pieces/` implement every active primitive and control with Sternbild design tokens. Caliper deletes the six unused blueprint control kinds (`range`, `toggle`, `picker`, `text`, `segmented`, and `readout`) from the format and deletes all hard-coded C++ panel and control draw paths from `blueprint_runtime.cpp`, `blueprint_controls.cpp`, and `blueprint_transport.cpp`. Native Caliper App chrome (landing screen, docking, and panes) and C++ instruments over Instrument ABI stay native C++.

### Panel Primitives

| `blueprint::Primitive` | Built-In Stock Piece | Primary v1 Interface Surface |
|---|---|---|
| `series` | `panel_series@1` (`piece.toml`, `ui.luau`) | `plot.begin`, `plot.line`, `plot.shaded`, `plot.plot_to_pixels`, `plot.draw_*`, `cmd.run` |
| `heatmap` | `panel_heatmap@1` (`piece.toml`, `ui.luau`) | `canvas.begin`, `canvas.image`, `canvas.rect`, `canvas.text`, `ui.tooltip`, `theme.colormap` |
| `points` | `panel_points@1` (`piece.toml`, `ui.luau`) | `plot.begin`, `plot.scatter`, `plot.scatter3d`, `canvas.begin`, `cmd.run` |
| `histogram` | `panel_histogram@1` (`piece.toml`, `ui.luau`) | `plot.begin`, `plot.bars`, `plot.draw_text`, `ui.tooltip` |
| `table` | `panel_table@1` (`piece.toml`, `ui.luau`) | `ui.begin_table`, `ui.table_setup_column`, `ui.table_headers_row`, `ui.table_source_rows` |
| `image` | `panel_image@1` (`piece.toml`, `ui.luau`) | `canvas.begin`, `canvas.image`, `canvas.rect`, `canvas.text`, `ui.tooltip` |
| `text` | `panel_text@1` (`piece.toml`, `ui.luau`) | `canvas.begin`, `canvas.text`, `ui.scroll`, `ui.text`, `ui.text_muted` |
| `scene` | `panel_scene@1` (`piece.toml`, `ui.luau`) | `scene.begin` (`delegate = true`), `scene.finish`, `canvas.begin`, `canvas.text` |

### Control Kinds

| `blueprint::ControlKind` | Built-In Stock Piece | State and Command Binding |
|---|---|---|
| `slider` | `control_slider@1` (`piece.toml`, `ui.luau`) | Renders `ui.slider` or `ui.slider_int` and writes `state.set` or `run.set_param` |
| `button` | `control_button@1` (`piece.toml`, `ui.luau`) | Renders `ui.button` and triggers `action:<name>` or `run:pause` |
| `transport` | `control_transport@1` (`piece.toml`, `ui.luau`) | Renders `ui.small_button` and `ui.slider_int` over `cursor` playback and step scrub |

The six retired blueprint control kinds (`range`, `toggle`, `picker`, `text`, `segmented`, and `readout`) stay available inside `primitive = "ui"` panels through `ui.range`, `ui.toggle`, `ui.checkbox`, `ui.combo`, `ui.input_text`, `ui.segmented`, and `ui.text_mono` ([Controls](../builder/controls.md#custom-widgets-in-ui-pieces)).

## Delivery and Roadmap

M9 (UI Piece Runtime) delivered the runtime in two phases. Later milestones extend UI pieces while builds stay green and saved blueprints and C++ instruments stay intact ([Milestones](../roadmap/milestones.md#later-milestones)):

1. **M9 Phase 1 (Runtime Foundation):** Done in [#110](https://github.com/sternbild-org/caliper/pull/110), [#111](https://github.com/sternbild-org/caliper/pull/111), and [#113](https://github.com/sternbild-org/caliper/pull/113). Caliper pinned Luau `0.748` in `cmake/Dependencies.cmake` for native targets and `caliper-views.wasm` with `-fwasm-exceptions`. Phase 1 shipped the strict type checker, sandbox caps, `UiCheckpoint` stack recovery, Sternbild error card, initial widget subset, and parity harness.
2. **M9 Phase 2 (Full Interface and Builder Integration):** Done in [#117](https://github.com/sternbild-org/caliper/pull/117), [#120](https://github.com/sternbild-org/caliper/pull/120), [#122](https://github.com/sternbild-org/caliper/pull/122), [#124](https://github.com/sternbild-org/caliper/pull/124), [#125](https://github.com/sternbild-org/caliper/pull/125), and [#128](https://github.com/sternbild-org/caliper/pull/128). Phase 2 completed the v1 `ui`, `plot`, `canvas`, `theme`, `sources`, `picks`, and `cmd` bindings across Caliper App and Caliper Web. It added `plot.heatmap`, interactive plot handles, canvas input, small-tensor images, Builder `bind` schemas, foreign-piece review cards (`SPC-53`), Caliper MCP tools, and test fixtures.
3. **M11 (Live Linked Views):** Done in [#130](https://github.com/sternbild-org/caliper/pull/130), [#132](https://github.com/sternbild-org/caliper/pull/132), [#142](https://github.com/sternbild-org/caliper/pull/142), [#149](https://github.com/sternbild-org/caliper/pull/149), and [#169](https://github.com/sternbild-org/caliper/pull/169). M11 fixed the `clicked` boolean and added a same-frame continuous channel from UI pieces to GPU views and the step cursor. It also embedded GPU scene views inside `ui` panels.
4. **M15 (Custom Interface Layer):** In progress. Pull request [#204](https://github.com/sternbild-org/caliper/pull/204) delivered the initial foundation and slider component. M15 unifies vector drawing across `canvas`, `plot`, and `scene`, and it adds host gestures, same-frame linked keys, `anim` motion, and `ui.area` layout. It also adds host-loaded furniture modules, gesture replay and a gallery in `blueprint.check`, exemplar rebuilds, and blueprint format cleanup. M22 verifies browser gallery parity, and native app chrome and C++ instruments stay native.
5. **M17 (Saved Instruments):** Done. M17 added saved and editable blueprint-based instruments and workspace pieces, opening any built-in exemplar as a saved instrument, undo across restarts (`SPC-41`), one undo step per agent turn (`AGT-20`), and instruments in separate processes (`COR-22`). [Saved Instruments](../builder/saved-instruments.md) shows the steps.
6. **M19 (Node Editor):** Planned. M19 adds a node editor for building and wiring instruments. Installable packages will extend Demo Manager when the ecosystem phase starts, with a catalog outside the app and an instrument entry type that installs pinned pieces without a Python environment.
7. **M20 (Compiled WebAssembly Modules):** Planned. M20 adds sandboxed Rust, C, or C++ modules compiled to WebAssembly for irregular CPU-heavy work in Caliper App and Caliper Web, with a managed `caliper setup` toolchain and cached builds (`SPC-21`).
8. **M22 (Browser Parity):** In progress. M22 brings M11 through M21 to Caliper Web with parity per component.

Between M11 and M17, M12 delivered a 2-D vector surface on the GPU and a command for custom model input, M13 delivered Caliper C++, and M14 delivered on-the-spot generation checks. M16 runs the Stable Diffusion demo in Caliper App, M18 adds recordings and timelines, and M21 adds the World-Model Playground.

## Alternatives

Caliper runs sandboxed Luau scripts over Dear ImGui and ImPlot in place of five alternative panel designs. Each panel design trades away frame determinism, GPU integration, static safety, or fast edit loops. For 2-D vector graphics, Caliper extends Dear ImGui `ImDrawList` instead of three external vector libraries.

### Embedded Web Views

Embedded HTML and JavaScript web views break the single-surface architecture of Caliper App. OS window composition places each native web view above the Metal view, thus Dear ImGui popups, tooltips, and menus clip behind it. Web views share no GPU buffers or textures with WGSL pieces, and every tensor transfer needs host copies.

Asynchronous IPC also moves HTML panels out of step with the `StepHistory` cursor, thus adjacent panels display different steps. Offscreen capture commands (`panel.render` and `caliper shot`) read only the Caliper App GPU surface and miss web view pixels completely. Each web view starts a separate renderer process per panel, which multiplies memory overhead and startup time. Embedded web views also conflict with Dear ImGui docking over keyboard focus and pointer capture. HTML panels then add a second design system of CSS and DOM rules beside Sternbild.

### JavaScript Engines

An embedded JavaScript engine such as QuickJS can bind to the same Dear ImGui and ImPlot APIs. QuickJS lacks a built-in type checker, thus `piece.check` misses type errors until a panel frame runs. Authors and agents then detect wrong argument types or absent fields only after they load the blueprint.

QuickJS also runs immediate-mode numeric loops more slowly than the Luau bytecode VM. Immediate-mode panels process arrays and emit hundreds of calls inside a 4 ms frame budget. Luau supplies both strict static analysis and fast bytecode execution inside one C++ library.

### Larger Declarative Schemas

A larger TOML and JSON schema can expose more layout containers, widget flags, and chart options. That schema still offers only a fixed widget menu. Authors cannot draw custom 2-D geometry, build bespoke domain interactions, or compute algorithmic layouts inside declarative tables. Every new visualization idea then waits for a C++ release and a schema revision.

### Python Widgets in the Training Script

Python UI code inside the training script runs with full OS privileges and no sandbox. Untrusted or foreign blueprints cannot safely execute arbitrary Python code on the local machine. The interface also couples to the training process, thus panels freeze or stop when the script pauses, crashes, or exits. Saved blueprints and offline recordings still need interactive panels in Caliper App and Caliper Web with no Python process.

### Guest WebAssembly and Live C++

Guest WebAssembly modules and live C++ plugins run near native speed, but both place a compiler inside every edit loop. Each panel edit needs an external toolchain such as `clang`, `rustc`, or Emscripten before Caliper loads the panel. External toolchains add build latency, setup failures, and binary compatibility hazards across macOS, Windows, and browsers. Luau avoids external compilers because `check_and_compile_ui_piece` checks and compiles `ui.luau` in memory in under a millisecond inside Caliper App and `caliper-views.wasm`. Thus Luau stays the language of the panel, and [compiled modules](#compiled-modules) serve only the heavy computation that a panel calls. Each module is compiled once, outside the edit loop of the panel.

### Vector Surface Renderers

Caliper evaluated four 2-D vector renderers on Apple M5 Max and Emscripten `6.0.13` with `-O3 -fwasm-exceptions`. Each native Metal test rendered a `1600x1200` physical RGBA8 target (`800x600` logical pixels at `2x` scale) with full GPU synchronization per frame. The benchmark scene mixed filled concave stars, stroked Bezier curves, and rotated rectangles and ellipses. Cubic curve strokes tested miter, bevel, and round joins across butt, round, and square caps. WebAssembly deltas measured compiled size above the baseline WebAssembly module.

| Dimension | Extended `ImDrawList` (`caliper_ui::VectorSurface`) | ThorVG (`v1.1.4`) | NanoVG (`ce3bf745eb2d`) | Rive C++ Runtime (`9002816d0f81`) |
|---|---|---|---|---|
| License and build | Apache-2.0 in-tree over MIT Dear ImGui, CMake (C++17) | MIT, Meson (no CMake) | zlib, Premake4 or manual C | MIT, Premake5 and offline shaders |
| Backends | Native Metal, Vulkan, WebGPU | CPU `SwCanvas`, OpenGL, `WgCanvas` (`wgpu-native`) | OpenGL only upstream | Metal, Vulkan with PLS and interlock, WebGPU |
| WASM delta (raw / gzip-9) | `+30,575 B` / `+13,351 B` | Sw `+148,179 B` / `+57,359 B`, Wg `+180,062 B` / `+58,878 B` | `+18,363 B` / `+8,002 B` (core only) | `2,542,044 B` / `1,054,648 B` total (`@rive-app/webgl2@2.55.1`) |
| 60 fps capacity (`<= 16.67 ms`) | `35,840` (`16.55 ms`, `3.43M` verts, `59` draws, load `3.15`) | `6,144` 4-thread (`16.14 ms`, load `2.13`), `1,792` 1-thread | `24,576` (`16.44 ms`, `49,152` draws, load `2.05`) | Not benchmarked (retained `.riv` artboards) |
| `4.0 ms` panel capacity | `~7,800` (`4,096` in `1.94 ms`, load `3.76`) | `640` 4-thread (`3.71 ms`, load `1.88`) | `~5,100` (`4,096` in `3.03 ms`, load `1.53`) | Not benchmarked |
| Hit tests (`32,768` shapes) | `0.030 ms` (`0.90 ns` per shape), analytical CPU | `0.290 ms` (`8.84 ns` per shape), post-sync integer pixels | None built-in | Retained `Artboard::hitTest` |
| Text atlas | Shared Sternbild atlas (`ImDrawList`) | Separate `tvg::Text` SFNT loader | Separate `fontstash` and `stb_truetype` | Separate HarfBuzz and SheenBidi |
| Visual parity (`1600x1200`) | `39.02 dB` PSNR vs NanoVG, `35.52 dB` vs ThorVG | Reference CPU anti-aliasing | `39.02 dB` PSNR vs `ImDrawList` | Retained PLS anti-aliasing |

Extended `ImDrawList` through `caliper_ui::VectorSurface` builds under CMake (Apache-2.0 in-tree over MIT Dear ImGui) and runs natively on Metal, Vulkan, and WebGPU. Text shares the Sternbild font atlas with Dear ImGui.

At 60 fps, `caliper_ui::VectorSurface` drew `35,840` mixed primitives in `16.55 ms` across `3.43M` vertices and `59` draws at load `3.15`. Within a panel budget of `4.0 ms`, it reached about `7,800` primitives and rendered `4,096` primitives in `1.94 ms` at load `3.76`. Its WebAssembly module added `+30,575 B` raw (`+13,351 B` gzip-9) over the baseline WebAssembly module. Analytical hit tests on the CPU scanned `32,768` shapes in `0.030 ms` (`0.90 ns` per shape) with no prior rasterization. Test cards matched NanoVG at `39.02 dB` PSNR and ThorVG at `35.52 dB` PSNR.

ThorVG `v1.1.4` uses an MIT license and a Meson build without CMake support. It lacks native Metal and Vulkan backends, thus desktop `WgCanvas` requires `wgpu-native` beside `MTLDevice` and `VkDevice`. ThorVG `Paint::intersects` queries require a completed sync and inspect integer pixels.

Without file loaders, `SwCanvas` added `+148,179 B` raw (`+57,359 B` gzip-9) to WebAssembly, and `WgCanvas` added `+180,062 B` raw (`+58,878 B` gzip-9). On four-thread NEON `SwCanvas`, 60 fps capacity stopped at `6,144` primitives (`16.14 ms`, load `2.13`) and dropped to `1,792` single-threaded. Within `4.0 ms`, `SwCanvas` drew `640` primitives (`3.71 ms`, load `1.88`) because CPU rasterization and a `0.96-1.25 ms` upload floor capped throughput. Hit queries through `Paint::intersects` took `0.290 ms` across `32,768` shapes.

NanoVG (`ce3bf745eb2d`) uses the zlib license and adds `+18,363 B` raw (`+8,002 B` gzip-9) for its WebAssembly core alone. Upstream NanoVG targets OpenGL only and provides no Metal, Vulkan, or WebGPU backend and no built-in hit tests. Its stencil-then-cover pipeline emits two draw calls per primitive. On Metal, NanoVG reached `24,576` primitives at 60 fps (`16.44 ms`, load `2.05`) and about `5,100` within `4.0 ms`. At `24,576` primitives, that pipeline issued `49,152` draws and raised CPU encode cost.

Rive C++ Runtime (`9002816d0f81`) uses an MIT license, but it targets retained `.riv` artboards instead of immediate-mode draw calls. Its build relies on Premake5, offline shader compilation, and separate HarfBuzz and SheenBidi text libraries. On Vulkan, Rive requires pixel-local storage (PLS) and interlock extensions absent in `src/host/renderer/vulkan_renderer.cpp`. Its published WebAssembly package (`@rive-app/webgl2@2.55.1`) ships a `2,542,044 B` raw (`1,054,648 B` gzip-9) module.

Caliper selects `caliper_ui::VectorSurface` (`src/host/ui_piece/ui_vector.h`), a C++17 vector surface over Dear ImGui `ImDrawList`. Each flush submits at most `16,384` triangles (`49,152` vertices) through `ImDrawList::PrimReserve` while `ImGuiBackendFlags_RendererHasVtxOffset` splits larger meshes cleanly. This chunk limit preserves the 16-bit `ImDrawIdx` ABI across Caliper App, Caliper JS, and Caliper SDK without a second GPU device. As a result, UI pieces share Sternbild fonts, one native GPU pipeline, fast analytical hit tests, and a `+13,351 B` gzip-9 WebAssembly delta.
