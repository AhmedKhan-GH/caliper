# Controls

A control is a widget in the blueprint that acts on one target. [Blueprint Format](blueprint-format.md#controls) lists the keys of the `control` table and the forms of `bind`. Blueprint format 4 keeps three active control kinds (`slider`, `button`, and `transport`) and lowers each kind to a built-in stock UI piece.

## Control Kinds

| Kind | Bind | Options | Value | Stock Piece |
|---|---|---|---|---|
| `slider` | `param:<name>`, `value`, or `state:<id>` of a number or an integer | `min`, `max`, `step`, `log`, `value` | Number | `control_slider@1` |
| `button` | `action:<name>` or `run:pause` | None | None | `control_button@1` |
| `transport` | `cursor` | `speed`, `keys` | The cursor | `control_transport@1` |

A control bound to a state shows the value of the state, thus `state.set` moves it too. Each `[[control]]` table accepts `closable = false` to prevent close commands (`control.not_closable`). When `[instrument]` sets `layout_locked = true`, every control stays non-closable until the layout unlocks (`layout.locked`).

The `min` and `max` options of a slider may be [references](state-and-references.md#reference-places). The control `step_pick` in the example below reads the first and the newest step of the cursor:

```toml
[[control]]
id = "step_pick"
kind = "slider"
title = "Step"
bind = "state:step"
options = { min = { state = "cursor", field = "first" }, max = { state = "cursor", field = "latest" }, step = 1 }
```

## Control Values

The command `control.set` sets the value of a slider that is bound to `value` or to a state, as a person's edit does. It adds the same `control` event with the origin of the caller. A control bound to a parameter, an action, the run, or the cursor takes its own command, and `control.set` refuses it with `control.not_settable`. A slider drag adds one event when the drag ends.

## Transport

A `transport` control moves the [time cursor](time-cursor.md#transport-control). A blueprint holds at most one transport, and a second one is `blueprint.too_many`.

## Custom Widgets in UI Pieces

Six control kinds (`range`, `toggle`, `picker`, `text`, `segmented`, and `readout`) left the blueprint format, and the parser refuses them with `blueprint.unknown_control_kind`. Their interactive widgets stay available inside `primitive = "ui"` panels ([UI Pieces](../development/ui-pieces.md#layout-and-widgets)), and formatted values also render in `primitive = "text"` panels ([Bound Text](bound-text.md)).

| Retired Blueprint Kind | UI Piece Replacement |
|---|---|
| `range` | `ui.range(label, lo, hi, min, max, opts?)` |
| `toggle` | `ui.toggle(label, value)` or `ui.checkbox(label, value)` |
| `picker` | `ui.combo(label, current, items)` |
| `text` | `ui.input_text(label, value, opts?)` |
| `segmented` | `ui.segmented(label, current, items)` |
| `readout` | `ui.text_mono(text)` or a `text` panel with `format` and `fields` |
