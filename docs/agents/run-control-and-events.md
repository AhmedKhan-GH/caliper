# Run Control and Events

An agent that uses Caliper MCP (`caliper-mcp`) can add a control to the open blueprint, change a parameter of the script attached to Caliper App, and read app events. This page describes the run commands, their approval rules and errors, and the command `events.wait`. Control commands appear in [Blueprint Format](../builder/blueprint-format.md).

Each command maps to one Caliper MCP tool with the first dot of its name replaced by `_`, such as `run_set_param` and `events_wait`.

## Run Commands

The run commands act on the script attached to the app. The app sends each request as a CONTROL message of the Caliper Net wire protocol 3.1 through its active viewer connection. The agent never talks to the script directly, and no request blocks on the script. A value or action reaches the script at its next step, and a `run` event reports the outcome.

| Command | Arguments | Result |
|---|---|---|
| `run.state` | None | `attached`, `script`, `control`, `why_not`, `state`, `step`, `steps_left`, `params`, `actions` |
| `run.set_param` | `name`, `value` | `name`, `value`, `pending` |
| `run.action` | `name` | `name`, `queued` |
| `run.pause` | `op` (`pause`, `resume` or `step`), `count` (1 to 1,000,000, for `step`) | `op`, `state` |
| `run.eval` | `values`, `buffer`, or `source` (1 to 4,194,304 finite `float32` elements), optional `shape`, `expand`, `key`, `reply`, `tag`, or `request_id` | `request_id`, `pending`, `result` |

`run.state` changes nothing. Its `state` is `none` before the first step of the script, then `running`, `pausing`, `paused`, `stepping` or `finished`. The key `step` is the count of `caliper.step()` calls, or null before the first one. The key `steps_left` counts the steps that remain while the run steps, and it is null otherwise. Each entry of `params` has `name`, `type` (`number`, `integer`, `boolean` or `choice`), `value`, `pending`, and when the script gave them, `min`, `max`, `log`, `choices` and `help`. Each entry of `actions` has `name`, `help`, `running` and `queued`. The keys `script` and `why_not` are absent when they do not apply.

`run.set_param` answers `pending: true`, because the value applies at the next step of the script. The script clamps the value to the range of the parameter. The `run` event of change `param` then carries the value after the clamp. Under `caliper.watch(model, optimizer)`, the next step is the next `optimizer.step()`.

`run.action` answers `queued: true`. The text that the action returns, or its error, comes back as a `run` event of change `action`. `run.pause` gives the state at the time of the request. A script pauses only at a step, thus a pause or a step before the first step fails with `run.no_step`.

## Approval Rules

The mutating run commands (`run.set_param`, `run.action`, and `run.pause`) have the effect class `run`. Each changes the running script and nothing in the workspace. It has no undo, and the journal does not record it. The origins `agent` and `mcp` need your approval. The origins `ui`, `builder` and `api` run it at once. `run.state` and `run.eval` have the effect class `read` and run with no card.

| Mode | A `run` command |
|---|---|
| Ask | Asks for a card |
| Accept edits | Asks for a card |
| Read only | Refused with `command.denied` |
| Allow all | Runs |

The card states the change and the script, such as "Set parameter lr to 0.005 in train.py. The change applies at the next step." Its buttons are `Allow once`, `Allow <words> for this session` (or `Allow always for this session` without a target), `Always allow`, and `Deny`. For `run.set_param` and `run.action`, both rule buttons name the target, such as "Allow changes of lr for this session" and "Always allow changes of lr".

The saved rule uses a target key such as `run.set_param:lr` in `agent-permissions.json`. Thus one rule covers one parameter or action rather than the whole command. The key for `run.pause` is the command name. Sliders and buttons in your own blueprint send values directly, thus they show no card.

## Run Command Errors

Each error has a code and one plain sentence.

| Code | Cause |
|---|---|
| `command.not_available` | The session has no run control, because the app does not run |
| `run.not_attached` | No script is attached to the app |
| `run.control_not_allowed` | The connection takes no control. The message gives the reason. |
| `run.unknown_param` | The script has no parameter of this name |
| `run.unknown_action` | The script has no action of this name |
| `run.bad_value` | The value has the wrong type, or it is not one of the choices |
| `run.no_step` | A pause or a step before the first step of the script |
| `run.refused` | The script or the hub refused the request, with its message |

A script allows control when it starts its server with `caliper.serve(control=True)`, which is the default. A hub allows control only when you start it with `--allow-control`. Thus you decide at the start of the run, and the agent cannot change it. The shared memory session of `caliper.show` takes no control. The run control needs the network connection that `caliper.watch` starts.

## Read-Only Model Evaluation

The command `run.eval` (`run_eval` in Caliper MCP and `cmd.run("run.eval", ...)` in `ui.luau`) evaluates a custom input tensor on the watched model. It accepts `values`, a Luau `buffer`, or a `source` slot reference, up to `4,194,304` finite `float32` elements (`16 MiB`, `eval_input_elements_max` in `registry/limits.toml`). An optional `shape` holds 1 to `8` positive integers whose product matches the element count. When `shape` is absent, the shape defaults to `[count]` for arrays and buffers, or to the resolved source shape for `source`. Optional `reply`, `expand`, `key`, and `tag` arguments select `scores` output, on-device `occlude` or `affine` batches, a per-key reply view, and a reply tag. When you send `request_id` alone, the command polls a retained reply without another forward pass.

For payloads up to `16,384` elements, the builder encodes little-endian IEEE-754 `float32` bytes into base64 chunks of `4,096` bytes (`data_b64`). For larger payloads such as a `3x512x512` tensor (`3 MiB`), the builder sends raw little-endian `float32` bytes as a Caliper Net v3.2 binary `Section` named `"input"` on the `Control` frame. `CommandJournal` stores compact tensor metadata (`buffer_bytes` and `shape`, or `source` and `shape`) on both success and error paths rather than full float arrays. A `3x512x512` `run.eval` buffer call records a `213 B` journal entry in `0.285 ms`.

During rapid pointer drags, `RunControls` keeps at most one `run.eval` request in flight for each requester and overwrites the pending slot of that requester with the newest input. A request without a key is one requester, and each `key` of a scores request is another ([Requests by Key](../development/ui-pieces.md#requests-by-key)). As soon as the active reply of a requester arrives, the transport sends the newest pending input of that requester immediately. Rapid UI piece updates thus stay responsive and never trigger `interpret.busy`.

Every completed evaluation publishes live sources on the watched model: `live:eval.input`, `live:eval.output`, `live:eval.probs`, and `live:eval.<module>.act`. An evaluation with `reply: "scores"` publishes only `live:eval.reply`, the tag, the model step and the log-probabilities of each row ([Scores Reply](../development/ui-pieces.md#scores-reply)). With a `key`, it publishes `live:eval.reply.<key>` in place of `live:eval.reply`, and a checkpoint serves every waiting key at the same model step. A single-sample evaluation also publishes `live:eval.single.*` sources. Batch evaluations leave these sources unchanged, so their shapes and retained steps remain stable. In `LiveCatalog`, 4-D `(B, C, H, W)` feature maps untile to `[C, H, W]` for `sources.tensor(slot)`. Panels can bind those sources beside training views while training plots stay unchanged.

`run.eval` carries `effect = "read"` and shows no review card for UI pieces (`client = "piece"`), read-only viewers, or `AgentMode::read_only` sessions. Review cards guard commands that alter the run or the workspace. `run.eval` runs under `torch.no_grad()` and `internal_forward()`. It saves and restores every submodule `training` flag and device RNG state, and it suspends interventions for the pass. It leaves optimizer state, parameter gradients, loss records, training `<module>.act` views, and step count untouched. Input validation bounds every payload to `4,194,304` finite `float32` elements (`16 MiB`) and rank `8`, and latest-wins coalescing bounds in-flight work to one request for each requester.

## Intervention Commands

An intervention changes a point of the model at a step boundary during a training or hosted inference run. Legacy requests pass `op: "ablate"` to zero a module output or one attention head slice. Structured requests pass `kind` (`"ablate"`, `"add"`, `"scale"`, `"clamp"`, or `"patch"`): `add` adds a scaled `vector` at `positions`, `scale` multiplies a dictionary `feature` by `multiplier`, `clamp` sets a `feature` to `value`, and `patch` substitutes clean activations from `source_prompt` (with optional `source_position`). A script offers interventions under `caliper.watch(model, optimizer)` or under a hosted inference watch (`caliper.watch(model, activations=False)`).

| Command | Arguments | Result |
|---|---|---|
| `intervene.points` | `match`, a glob over the point names | `points`, each with `point`, `kind` (`module` or `head`), `module`, `head`, `type` and `shape`, plus optional `probe`, `layer` and `pattern` |
| `intervene.set` | `point`, plus `op: "ablate"` or structured `kind` (`ablate`, `add`, `scale`, `clamp`, `patch`) and optional `feature`, `positions`, `multiplier`, `value`, `vector`, `source_prompt`, `source_position`, `dictionary`, `from_step`, `until_step` | `point`, `op`, `pending: true` |
| `intervene.clear` | `point` (with optional `op` and `feature`), or `all: true` | `cleared` (the points) and `pending: true` |
| `intervene.list` | None | `interventions`, each with `point`, `op`, `from_step`, `until_step`, `since_step`, `state` (`pending`, `active` or `ended`), plus optional `feature`, `positions` and `error` |

Each module of `model.named_modules()` is a point, with its dotted name, such as `blocks.0.attn`. A module gives heads when it has an integer attribute `num_heads`, `n_heads` or `n_head`, and one child `nn.Linear` named `out_proj`, `o_proj`, `c_proj` or `proj` whose `in_features` divides by the head count. Each head is then a point `<module>#<h>`, such as `blocks.0.attn#3`. A module of the class `nn.MultiheadAttention` gives no heads, because it never calls its `out_proj`. Multiple `scale` and `clamp` interventions can share a layer on distinct features.

`intervene.set` answers at once, and the script applies the intervention at its next step. A `run` event of change `intervene` then reports each applied change, with the `point`, the `op` and the `step`. The `op` is null when the interventions of the point were cleared. The commands have the effect class `run`, thus they follow the Approval Rules above. A rule allows one point, with the key `intervene.set:<point>` or `intervene.clear:<point>`, and clearing all interventions always asks.

| Code | Cause |
|---|---|
| `intervene.unknown_point` | The model has no point of this name |
| `intervene.unknown_dictionary` | Feature interventions require a registered dictionary write point |
| `intervene.bad_request` | Feature, position, vector, or patch parameters are invalid |
| `intervene.bad_range` | `until_step` is not above `from_step`, or a step is in the past |
| `intervene.not_supported` | The attached script did not announce `interventions` |

The run command errors above also apply, such as `run.not_attached`.

Semantic probes keep `kind: "module"` and add `probe`, `layer`, and `pattern` metadata. The `probe` value is `resid_pre`, `attn_out`, `mlp_in`, `mlp_out`, or `attn_pattern`. The `layer` value is the decoder layer index, from zero. The read-only `attn_pattern` probe uses `softmax` for attention weights. Other semantic probes set `pattern` to null. Legacy module and head points omit these fields, and the Caliper MCP tool `intervene_points` preserves the same fields.

## Toggle Control

A control of the kind `toggle` bound to `intervene:<point>` sets the ablation of the point while it is on and clears it when it is off. A toggle bound to `param:<name>` of a boolean parameter sets that parameter. The click of the person has the origin `ui`, thus it runs at once and shows no card. A toggle is disabled, with the reason beside it, when no script is attached, when the script takes no interventions, or when the model has no such point. `control.create` takes the bind `intervene:<point>`, as [Blueprint Format](../builder/blueprint-format.md) describes.

## Events

The app keeps the last 1,024 events in a ring. The command `events.wait` returns the events after a cursor.

| Argument | Meaning |
|---|---|
| `cursor` | The cursor of the previous result. The default 0 reads from the oldest event that the ring keeps. |
| `kinds` | Only these kinds. Every kind when absent. |
| `panels` | Only the events of these panels or controls. An event without a panel never matches. |
| `limit` | The most events returned, from 1 to 256. The default is 64. |
| `timeout_s` | How long to wait for a first event, from 0 to 60 seconds. The default is 10. The value 0 answers at once. |

The result holds `events`, `cursor`, `lost` and `more`. The new `cursor` is past every event that the call looked at, also the events that did not match, thus the next call does not read them again. The key `lost` counts the events after the given cursor that the ring dropped before the call. The key `more` is true when more matching events wait beyond `limit`.

When matching events wait, the call answers at once. Otherwise it holds the request until one arrives or `timeout_s` ends. Other commands run while the call waits. `caliper-mcp` waits for the answer up to `timeout_s` plus the margin of a Caliper API call. Hovers never enter the ring.

Each event has the keys `seq`, `time`, `kind`, `panel`, `view` and `origin`. The key `seq` grows by one with each event, starting at 1. The key `time` is UTC ISO 8601 with milliseconds. The keys `panel` and `view` are null when they do not apply. The key `origin` is `ui` for the person, `script` for the running script, and otherwise the origin of the command. The kind adds its own keys.

| Kind | Cause | Keys of the kind |
|---|---|---|
| `pick` | A click on an item of a scene, or `selection.set` | `entity`, `primitive`, `index`, `row_id`, `position`, `fields`, `annotation`, and `pixel` for an image |
| `select` | A selection in a scene, made or cleared | `entities`, `truncated` |
| `control` | The person finished an edit of a control, or `control.set` set one | `control`, `bind`, `value`, and `key` when a shortcut made the change |
| `state` | A state variable changed | `state`, `value`, `previous`, `writer` |
| `cursor` | The time cursor changed | `change`, `step`, `first`, `latest`, `playing`, `speed` |
| `run` | The attached script changed | `change`, then the keys of the change |
| `blueprint` | A command changed the open blueprint | `command`, `event`, `instrument` |
| `approval` | A card asked or was decided | `approval`, `command`, `state`, `target` |
| `program` | A program changed its state or issued a warning ([GPU Programs](gpu-programs.md#program-events)) | `program`, `change`, `host`, `half`, `pass`, `code`, `message`, `line`, `column` |
| `chat` | An item of the side chat conversation appeared or changed its status, or the header of the chat changed ([Conversation Commands](side-chat.md#conversation-commands)) | `state`, `stamp` |

A pick in a scene panel has the panel id in `panel` and the name of the scene in `view`. A pick or a selection in a live view outside a blueprint has `panel` null. The key `index` is the index of the item in the batch that the script sent. The key `row_id` is its row in the source tensor of the script, or null. The key `position` is the point that the click hit in scene coordinates, or null without depth. Each entry of `entities` in a selection has `entity`, `primitive`, `indices` and `row_ids`, and an empty list means that the selection was cleared. The key `truncated` is true when the selection held more than 32,768 items.

The key `fields` of a `pick` event holds the pick fields of the item, such as `row`, `column`, `x`, `y`, `z`, `value` and `step` for a surface ([Pick Fields](../builder/scene-entities.md#pick-fields)). The key `annotation` is set when the pick hit a label or a marker. The `writer` of a `state` event is a control id, a panel id or the command name. The `change` of a `cursor` event is `live`, `held`, `playing`, `moved` or `clamped`. A move by play or by a new live step adds no event.

A `control` event is one event for each finished edit. A slider sends each value to the script while you drag it, but the ring gets only the last value, at the end of the drag or typed entry. A button gives one event for each click.

| Change of `run` | Keys | Cause |
|---|---|---|
| `state` | `state`, `step` | The run state changed |
| `param` | `name`, `value`, `step` | The script applied a parameter at a step |
| `action` | `name`, `status`, `text` | An action ended with `ok` or `error` |
| `attach` | `attached`, `script` | A script was attached or detached |
| `intervene` | `point`, `op`, `step` | The script applied or ended an intervention at a step |

A `chat` event has the origin `ui` and holds no text of the conversation. Its `state` is the state of the chat, and its `stamp` is the stamp of the newest change. The app adds at most one in a frame, and a text that only grows adds none. Only the origin `ui` reads the items, with `chat.get`.

A `blueprint` event comes from the journal. Its `event` is `do`, `undo` or `redo`, and `instrument` is the id of the blueprint that is open after the command. An `approval` event has the `state` `pending`, `approved`, `denied` or `expired`. It also comes for a run command that you deny or that expires. For a run command, `target` names the parameter or the action.

The `step` of a `run` event is the step of the script when it changed, or null before the first step.
