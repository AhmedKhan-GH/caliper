# Blueprint Format

Blueprint format version 4 (`caliper_blueprint = 4`) is the unified format for instruments written as blueprints. Every blueprint begins with `caliper_blueprint = 4` and an optional `[instrument]` table (`"instrument"` in JSON) with no `id` key. The manifest `<stem>.caliper.toml` is the sole source of a saved blueprint instrument's ID. Earlier format versions (`0`, `1`, `2`, and `3`) are retired, and the reader refuses any version other than `4` with `blueprint.unsupported_version`. The JSON Schema is `src/builder/blueprint/schema/caliper-blueprint-v4.schema.json` (`$id = "urn:caliper:schema:blueprint:v4"`), and Caliper MCP (`caliper-mcp`) serves it at `caliper://schema/caliper-blueprint-v4.schema.json`.

Whether a blueprint reads static workspace tables or connects to live tensors, step history, scenes, controls, state and GPU programs is a property of what the blueprint declares, not a separate blueprint subtype.

## Blueprint Keys

A blueprint declares optional `[instrument]` metadata (`title`, `description`, `layout_locked`, `x`), `source` entries, `panel` entries and a `layout`. A blueprint can also declare live and interactive keys that connect panels to runs, kept steps, state variables, controls and GPU programs. This table lists the interactive and live keys and the page that describes each one.

| Key | Place | Content | Page |
|---|---|---|---|
| `state` | Top level | An array of state variables, at most 64 | [State and References](state-and-references.md) |
| `history` | Source | The number of recent steps that Caliper keeps | [Time Cursor](time-cursor.md) |
| `window` | Transform `op` | A step over the kept steps | [Time Cursor](time-cursor.md#window-step) |
| `surface`, `path` | Transform `op` | The two operators | [Operators](operators.md) |
| `entity` | Scene panel | An array of entities, at most 64 | [Scene Entities](scene-entities.md) |
| `annotation` | Panel | An array of labels, thresholds, bands and markers, at most 64 | [Annotations](annotations.md) |
| `select`, `box`, `views` | Scene panel options | A pick that writes state, the data box and the saved views | [Scene Entities](scene-entities.md) |
| `legend` | Series panel option | The legend of a series panel | [Annotations](annotations.md#legends-and-scale-bars) |
| `format`, `fields` | Text panel options | A bound text and its values | [Bound Text](bound-text.md) |
| `slider`, `button`, `transport` | Control `kind` | The three active control kinds | [Controls](controls.md) |
| `state:<id>`, `cursor` | Control `bind` | The state and the cursor as targets | [Controls](controls.md) |
| `shares`, `min` | Layout | The shares of a split and the minimum of a leaf | [Layout Shares](#layout-shares) |
| `closable` | Panel and control | Whether a user or a command can close the component | [Non-Closable Components](#non-closable-components) |
| `layout_locked` | `[instrument]` | Whether the instrument fixes its layout and blocks close actions | [Layout Lock](#layout-lock) |
| `params` | Program | Named numbers that the program reads | [Operators](operators.md#program-parameters) |
| `tensor` | Program output `kind` | An output that the script publishes as a live tensor | [Operators](operators.md#tensor-output) |
| `piece` | Top level | An array of inline pieces | [Pieces](#pieces) |
| `piece`, `bind`, `panel` | Program | The instance of a piece: its pin, its bindings and its scene panel | [Pieces](#pieces) |

A binding reference can stand at some of these keys. [State and References](state-and-references.md#reference-places) lists the places.

## Version Rules

Every blueprint starts with `caliper_blueprint = 4` before its first table, and the canonical writers always emit `caliper_blueprint = 4`. The `[instrument]` table is optional and holds only optional `title`, `description`, `layout_locked`, and `x` keys. The reader accepts version `4` only and refuses any other version (including retired versions `0`, `1`, `2`, and `3`) with `blueprint.unsupported_version`.

A saved blueprint-based instrument in a workspace loads when its blueprint states `caliper_blueprint = 4`. Run `caliper install <folder>` to install a blueprint instrument into the user instruments folder. Caliper App refuses any other format version before it opens the instrument ([Refusal Messages](../reference/refusal-messages.md#blueprint-based-instruments)).

## Frozen Panel Primitives

The eight declarative panel primitives (`series`, `heatmap`, `points`, `histogram`, `table`, `image`, `text`, and `scene`) are frozen in `blueprint::kFrozenPanelPrimitives`, and Caliper adds no new declarative primitive. At runtime, each frozen primitive lowers to its built-in stock Luau UI piece (`panel_<primitive>@1`), while `primitive = "ui"` hosts custom scripted panels ([UI Pieces](../development/ui-pieces.md#panel-and-control-library-mapping)).

## Scene Panel

A panel with `primitive = "scene"` shows a live scene of the attached script. Its one slot, `scene`, is required. The slot holds `live:<scene name>`, the name that `catalog.list` gives for the scene, and not a source id. A scene panel with at least one [entity](scene-entities.md) needs no `scene` slot.

```toml
[[panel]]
id = "world"
primitive = "scene"
title = "Model"
bind = { scene = "live:model" }
options = { up = "+z", axes = true }
```

| Option | Type | Default | Meaning |
|---|---|---|---|
| `up` | `+x`, `-x`, `+y`, `-y`, `+z` or `-z` | The scene's own | The axis that the view keeps upright |
| `view_camera` | Orbit table or entity path | The scene's own | The camera that the panel opens on |
| `include` | 1 to 64 entity path patterns | Every entity | The entities that the panel draws |
| `exclude` | 1 to 64 entity path patterns | None | The entities that the panel does not draw, after `include` |
| `labels` | Boolean | `true` | Whether the panel draws the entity labels |
| `axes` | Boolean | `true` | Whether the panel draws the axes and the ground grid |
| `scale_bar` | Boolean | `false` | Whether the panel draws a scale bar in the units of the scene |
| `box` | `auto` or three positive numbers | `auto` | The proportions of the data box of the entities |
| `views` | At most 16 tables | None | The saved views of the camera |
| `select` | `{ state, field, entity }` | None | The state that a pick writes |
| `x_label`, `y_label`, `z_label` | Text | None | The titles of the axes of the data box |

An orbit table has the keys `target`, `distance`, `azimuth` and `elevation`. In a pattern, `*` matches one path segment and `**` matches any number of segments. A scene that the script does not send shows "Source offline", and the validator warns with `blueprint.unresolved_source`, because a live scene can come later.

In the app, the blueprint page draws the panel from the live scene of the attached script. A drag orbits the view, the wheel zooms, a click picks and a shift-drag selects. The panel sends its picks and selections to the event ring as `pick` and `select` events that carry its panel id. [Run Control and Events](../agents/run-control-and-events.md) lists their keys. The command `panel.data` of a scene panel gives `{"scene": "<name>"}` and, for each entity, the shape, the minimum, the maximum and the values of its arrays. It also gives the programs of the panel ([Caliper API](../agents/http-api.md#get-v0blueprint)).

## Controls

The array `control` holds the controls of the blueprint. A control acts on one target.

| Key | Type | Required | Meaning |
|---|---|---|---|
| `id` | Id | Yes | The id of the control. Panels and controls share one set of ids. |
| `kind` | `slider`, `button`, or `transport` | Yes | The widget |
| `title` | Text, at most 256 characters | No | The label. The default is the `id`. |
| `closable` | Boolean | No | Whether a user or a command can close the control. The default is `true`. |
| `bind` | Target string | Yes | The one target of the control |
| `options` | Table | No | The options of the kind |

The `bind` string has one of these forms:

- `param:<name>` is a parameter that the script registered with `caliper.param` in Caliper Py.
- `action:<name>` is an action that the script registered with `caliper.action`.
- `run:pause` is the pause and the resume of the run.
- `value` is a value that the blueprint holds.
- `state:<id>` is a [state variable](state-and-references.md).
- `cursor` is the [time cursor](time-cursor.md#transport-control) of a `transport` control.

Blueprint format 4 keeps three active control kinds (`slider`, `button`, and `transport`) and lowers each one to a built-in stock UI piece (`control_slider@1`, `control_button@1`, and `control_transport@1`). [Controls](controls.md) describes each kind and lists the `ui.*` widgets in `primitive = "ui"` panels that replace the six retired kinds (`range`, `toggle`, `picker`, `text`, `segmented`, and `readout`).

| Kind | Targets | Options |
|---|---|---|
| `slider` | `param:<name>`, `value`, `state:<id>` | `min`, `max`, `step`, `log`, `value` |
| `button` | `action:<name>`, `run:pause` | None |
| `transport` | `cursor` | `speed`, `keys` |

A slider bound to a parameter takes the range and the scale of the parameter when `min`, `max` or `log` is absent, and it sets the parameter while you drag it. The script clamps every value to its own range, thus a slider can show a narrower range but not a wider one. A slider bound to `value` holds its value, which starts at the option `value` or at `min`. A button bound to an action runs it. A button bound to `run:pause` pauses a run that runs and resumes a run that is paused. A control sends its value to the attached script directly, so it shows no approval card. Each finished edit gives one `control` event with the origin `ui`.

## Programs

The array `program` holds at most 16 GPU programs. A program is WGSL source with a declaration of its inputs, its output and its limits. The keys are `id` (at most 55 characters), `title`, `wgsl` (at most 64 KiB), `entry`, `inputs` (at most 8, each `{var, source}` with a source `live:<name>`), `output`, `limits` (`time_ms`, `memory_mb` and `every`) and `workgroups`. The output has the `kind` `geometry` or `pixels`. A geometry output names a scene `panel`, and optionally an `entity`, a `part` of `points` or `lines`, `max_count`, the `arrays` and a `style`. A pixels output has `width`, `height` and `format`. The validator holds each program to the limits of the sandbox, and it reports a target that is not a scene panel of the blueprint as `blueprint.unknown_panel`. [GPU Programs](../agents/gpu-programs.md) describes the keys, the limits and what the script does with a program. A program that holds the key `piece` has another form, which the next section describes.

## Pieces

A program is either a one-pass program or an instance of a piece. An instance holds the keys `id`, `title`, `piece`, `bind`, `panel` and `params`. It holds none of the keys `wgsl`, `entry`, `inputs`, `output`, `limits` and `workgroups`, and a mix of the two forms is `program.form_mixed`. The key `piece` is a pin with `name`, `version`, `hash` and `from`. The key `from` is `library` (the default), `workspace` or `inline`. The key `bind` maps each input of the piece to `live:<tensor>` or to `program:<id>/<resource>`. The key `panel` names a scene panel, and a program of a piece that draws needs it. The key `params` gives each parameter a number or a binding reference, at most 16 names.

The top-level array `piece` holds inline pieces. Each one has the keys of a `piece.toml` manifest, and its table `files` holds the WGSL under `common`, `derive` and `draw`. Two inline pieces may not share a name and a version. The validator checks each inline piece on its own, and a program that pins an inline piece draws only when the piece is whole. A pin that names a piece that its source lacks, or a hash that differs, does not make the blueprint invalid. The blueprint opens, and the state of the program is `refused` with `piece.missing` or `piece.hash_mismatch`. [Pieces](../agents/pieces.md) describes the manifest, the halves, the hash and the commands.

## Old Stage Tables

Library pieces replace the old `stage` array. A blueprint with a `[[stage]]` table opens without that stage. The report gives one `blueprint.stage_replaced` warning per table at `stage[<index>]`. Each message identifies the stage's kind, entity, and panel, and explains the replacement piece. The next save omits the stage and its review hash. Review hashes for programs stay in the blueprint.

## Provenance

The table `provenance` marks a blueprint from someone else. It has `foreign` (true), `from` (a text that names the origin) and `reviewed`, a list of `{target, sha256}`. A target is `program:<id>`, and the hash is the SHA-256 of its WGSL. In a foreign blueprint, a program runs only when its hash is in `reviewed`, and else its state is `review`. A blueprint without `provenance` is the person's own. No command writes `provenance`, and `blueprint.set_text` refuses a text whose `provenance` differs from the open blueprint's with `blueprint.provenance_locked`.

## Control Layout

A control is a leaf of the layout, as a panel is. A leaf is an id, and the id names a panel or a control. The commands `layout.place` and `layout.set` accept control ids. In a vertical split, a control leaf takes the height of one control row.

A blueprint with no `layout` places its panels in a default grid. When the blueprint has controls, the default root is a vertical split of two children: the panels, then one horizontal split of the controls in declaration order. A single control is a leaf and not a split. The validator warns with `blueprint.unplaced_panel` for a control that the layout does not place.

## Layout Shares

A split takes the key `shares`: one positive number for each child. It replaces `ratio`, and a split with both is `blueprint.bad_layout`. A leaf may be a table `{ panel = "<id>", min = [columns, lines] }`, whose minimum is in characters and lines of the text scale, from 4 to 400 each.

```toml
[layout]
split = "vertical"
shares = [6, 3, 1]
children = [
  { split = "horizontal", shares = [3, 2], children = [{ panel = "world", min = [48, 20] }, "detail"] },
  "loss",
  { split = "horizontal", children = ["lr", "pause", "transport", "now"] },
]
```

Each child first gets its minimum. The rest of the space goes to the children in proportion to their shares. A child whose share falls below its minimum keeps the minimum, and the other children share the rest again. When the minimums do not fit, the children share the space in proportion to their minimums. The result has whole pixels. A control leaf keeps its height. The command `layout.set` takes the nodes with `shares` and `mins`.

## Non-Closable Components

A panel or a control accepts the optional boolean key `closable`. The default value is `true` when the key is absent. Set `closable = false` to keep a required component open during a session.

```toml
[[panel]]
id = "probe"
primitive = "scene"
title = "MNIST Probe"
closable = false
bind = { scene = "live:mnist" }
```

When `closable` is `false`, the app and Caliper Web hide the close button and ignore the Delete key. The command `panel.remove` fails with `panel.not_closable`, and `control.remove` fails with `control.not_closable`. Set `closable` to `true` or `null` with `panel.patch` or `control.patch` before you remove the component.

## Layout Lock

The `[instrument]` table accepts the optional boolean key `layout_locked`. The default value is `false` when the key is absent. Set `layout_locked = true` to lock the whole instrument.

```toml
[instrument]
title = "MNIST Probe"
layout_locked = true
```

When `layout_locked` is `true`, every panel and control becomes non-closable and the layout stays fixed. The app hides panel close buttons, disables title strip drags and disables divider drags. The browser page hides panel close buttons and shows `layout locked` in the status bar. The commands `panel.create`, `panel.remove`, `control.create`, `control.remove`, `layout.place` and `layout.set` fail with `layout.locked` (with `where` set to `"instrument.layout_locked"`). Use `layout.lock` with `locked = false`, or click Lock Layout in the page bar, to unlock the instrument.

## Control Commands

The commands `control.create`, `control.patch` and `control.remove` edit the open blueprint as the panel commands do. Each one has a dry run, a diff, review for the origins that have it on, one undo step and a journal entry.

`control.create` takes `id`, `kind` and `bind`, and optionally `title`, `closable`, `options`, `place` and `dry_run`. The argument `place` takes `target`, `where` (`beside`, `above`, `below` or `tabbed`) and `ratio`, and its target can be a panel or a control. Without `place`, the control joins the row of controls under the layout. `control.patch` takes `id` and a merge patch of `kind`, `title`, `closable`, `bind` and `options`. A key set to null is removed, and the id cannot change. `control.remove` takes `id` and removes the control from the layout. It fails with `control.not_closable` when `closable` is `false`, and with `layout.locked` when `layout_locked` is `true`.

The result of `control.create` and `control.remove` holds `id`, `warnings`, `diff` and `applied`. The result of `control.patch` holds `control` instead of `id`. A control id that exists fails with `control.exists`, and an unknown one fails with `control.not_found`.

## Validator Codes

Controls, scenes and programs use these validator codes:

| Code | Stage | Cause |
|---|---|---|
| `blueprint.unknown_control_kind` | Parse | A `kind` that is not `slider`, `button`, or `transport` |
| `blueprint.unsupported_control` | Validate | A kind of the format that this app version does not draw yet |
| `blueprint.control_mismatch` | Validate | A target that the kind cannot take, or an option of another kind |
| `blueprint.bad_binding` | Validate | A `bind` that does not match the target forms, or a scene slot that is not `live:<name>` |
| `blueprint.duplicate_id` | Validate | A control id that is also a panel id |
| `blueprint.unknown_panel` | Validate | A layout leaf that names no panel and no control |
| `blueprint.out_of_range` | Validate | A slider with `min` not below `max`, a `step` not above 0, or `log` with `min` not above 0 |
| `blueprint.too_many` | Validate | More than 64 controls, more than 64 patterns or more than 16 programs |

## Interactive Codes

Interactive keys add these codes. The pages named above state when each one applies.

| Code | Severity | Cause |
|---|---|---|
| `blueprint.bad_reference`, `blueprint.reference_not_allowed`, `blueprint.unknown_control`, `blueprint.unknown_state`, `blueprint.unknown_panel`, `blueprint.unknown_field`, `blueprint.reference_type`, `blueprint.reference_cycle`, `blueprint.reference_in_history` | Error | A binding reference that is wrong ([State and References](state-and-references.md#reference-errors)) |
| `blueprint.history_not_allowed`, `blueprint.no_history` | Error | `history` on a source that is not a live tensor, and a `window` over a source that keeps no steps |
| `blueprint.operator_shape` | Error | An operator input of another rank, or a column past the last |
| `blueprint.bad_format` | Error | A bound text that does not parse |
| `program.params_mismatch` | Error | A `Params` struct whose fields differ from the names |
| `blueprint.state_writers` | Warning | Two controls write one state variable |
| `blueprint.not_built` | Error | A key that is part of the format but not built: annotations on heatmaps and images, `legend` set to `true` or `false` outside a series panel, and `scale_bar` outside a scene |

## Piece Codes

The keys of pieces add these codes to the validator.

| Code | Cause |
|---|---|
| `program.form_mixed` | A program with a `piece` pin that also holds a key of the one-pass form |
| `blueprint.missing_key` | A program that pins an inline piece with a draw half and names no `panel` |
| `blueprint.bad_value` | A pin hash that is not `sha256:` and 64 lowercase hex digits, or a name of a parameter that is not a WGSL name |
| `blueprint.too_many` | A program with more than 16 `params` |
| `blueprint.duplicate_id` | Two inline pieces with the same name and version |
| `piece.bad_name`, `piece.bad_manifest`, `piece.unknown_import` | An inline piece that breaks the rules of its name, its manifest or its imports |
| `piece.bad_binding`, `piece.cycle` | A binding that is not `live:<tensor>` or `program:<id>/<resource>`, names a program that the blueprint lacks, or names a resource of its own program |
| `blueprint.unknown_panel`, `program.bad_target` | A `panel` that is no panel of the blueprint, and a `panel` that is not a scene panel |

The code `blueprint.unsupported_control` is no longer given, because Caliper lowers all three active control kinds (`slider`, `button`, and `transport`) to stock UI pieces.
