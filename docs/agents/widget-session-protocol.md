---
kind: reference
---

# Caliper Agent Session Protocol

This page defines how Caliper App opens a widget session with Caliper Agent, what a prompt holds, and what each answer carries.

## Widget Session Startup

Before opening the session, the app begins a stacked preview of the open blueprint with `preview.begin`. The call comes from the `ui` origin with the target as its scope, as [Caliper HTTP API](http-api.md) describes for `X-Caliper-Preview`. The app then sends `session/new` with the preview id in `_meta.caliper.widget`:

```json
{"cwd": "/path/to/workspace", "mcpServers": [],
 "_meta": {"caliper": {"widget": {
   "target": {"kind": "panel", "panel": "curves"},
   "preview": "widget-curves",
   "scope": ["blueprint.get", "panel.patch"]}}}}
```

| Target | Fields |
|---|---|
| A panel | `{"kind": "panel", "panel": <panel id>}` |
| A selection | `{"kind": "selection", "panel": <panel id>}` |
| A dropped file | `{"kind": "dropped_file", "loader": <loader id>, "catalog": [<catalog ids>]}` |
| A property | `{"kind": "property", "panel": <panel id>, "path": "options.colormap"}`, or `"source"` in place of `"panel"` |

- `preview` is required and must match the id of a preview that the app began.
- `scope` is optional. Without it, the agent uses the full scope for the target kind.

The agent checks the field against strict bounds: at most 64 KiB and 16 levels, panel and source ids in blueprint form (a lowercase letter followed by at most 63 lowercase letters, digits, `_`, or `-`), a property path of at most 8 dotted names, at most 16 catalog ids, and at most 64 scope names. If a field is invalid, or a scope exceeds the rule, the agent refuses the session with error -32602 and `data.code` `agent.bad_widget`. A `session/new` without this field opens a session in the general role.

The answer session id starts with `widget-`. Its `_meta.caliper.widget` repeats the target, scope, and preview. Its config options are `model` and `effort` (on the Anthropic endpoint), with defaults `claude-haiku-5-5` and `low`. No review option exists, because every change stays in a preview until you accept or reject it.

## Context Bundle

Before your request, the app sends what the model needs about the target. `build_context_bundle()` builds the bundle from the workspace. It returns the prompt content blocks, the tool scope from [Tool Scope](widget-agent.md#tool-scope), and the `_meta` object for `session/new`.

| Part | Content | Bound |
|---|---|---|
| Blueprint fragment | The target panel and the sources it binds, through their `from` chains, as canonical TOML. The layout with the panel marked, plus ids, primitives, and titles of other panels | 16 KiB, at most 64 other panels |
| Source | For each catalog source at the root of those chains, its catalog entry and a sample: 20 table rows or at most 1,024 tensor values | 8 KiB each, at most 4 |
| Render | The panel as a PNG, 640 by 400, when the model supports vision and the app can draw it | 1 MiB |
| Selection | The panel, points or range, selected rows with columns, and range bounds | 1,000 rows, 32 KiB |
| Loader | For a dropped file, in place of the blueprint fragment and render: the import loader with the entry and sample of each output | 8 KiB |
| Property | For a property: its path, current value, and its slice of the edit command argument schema beside the fragment | 8 KiB |

The first block is text. It names the target, marks subsequent blocks as workspace data rather than instructions, and lists omitted parts. Each part uses a `resource` block, or a `text` block for an agent without embedded context support. Its text sits between `<caliper-data part="...">` and `</caliper-data>`. The app escapes markers inside the data, thus a cell or title cannot end its block. The render uses an `image` block, and every block carries `annotations.audience: ["assistant"]`.

The bundle text stays at most 64 KiB. Given the model context length, text and image together take at most a quarter of it, at four characters per token. When they exceed that budget, the app drops parts in order: sample rows, the list of other panels, the render, sources of the blueprint fragment, catalog entries, and selection rows. The target itself always stays.

## Prompts

`session/prompt` accepts four content block kinds. The agent declares `promptCapabilities.image` and `promptCapabilities.embeddedContext`:

| Block | Model Input |
|---|---|
| `text` | The text |
| `resource` with `text` | The text |
| `resource_link` | A line that names the resource |
| `image` (PNG, JPEG, GIF, or WebP, at most 3.75 MB) | The image when the model supports vision, or a line that notes its omission |

The agent withholds any block whose `annotations.audience` names only the user. A prompt holds at most 4 images and 200,000 characters of text. A follow-up prompt in the same session continues the conversation on the same preview.

## Answers

The answer to `session/prompt` carries the stop reason. Under `_meta.caliper`, it carries token counts in `usage` and, for a widget session, `widget`:

```json
{"stopReason": "end_turn",
 "_meta": {"caliper": {"usage": {...},
                       "widget": {"preview": "widget-curves", "edits": 1, "handoff": null, "limit": false}}}}
```

| Field | Meaning |
|---|---|
| `preview` | The session preview id |
| `edits` | Number of edits in this prompt that changed the preview |
| `handoff` | `null`, or `{"kind", "reason"}` when the request belongs in the side chat |
| `limit` | Whether the prompt stopped at its limit |

**Handoff.** When a request does not fit the target or tools, the model calls the session tool `handoff` with a `kind` (`build_from_scratch`, `loader`, `project_code`, `explanation`, `another_target`, or `outside_scope`) and one sentence. The prompt ends at once with `end_turn`, and the `handoff` field populates. A thought with `_meta.caliper.status` `handoff` carries the same kind and sentence.

**Limits.** A prompt makes at most 6 model requests and 8 tool calls. Each request asks for at most 8,000 output tokens. The option `--widget-requests <n>` changes the request limit from 1 to 20. A prompt that reaches a limit ends with `max_turn_requests`. It also sends a thought with `_meta.caliper.status` `limit`, `edits` (applied edit commands), and `next` (the first unexecuted command, or `null`). The reply states that the change is incomplete, lists preview edits, and notes that Accept applies them or Refine continues. For example: "The change is not finished: the agent stopped at its limit of 6 model requests after 2 edits (source.add, panel.create). Accept applies the edits shown, or Refine lets it finish." The app displays the full reply on the card under LIMIT and the edit count.

## Session Closing

`session/cancel` stops an active prompt, which answers `cancelled` while leaving the preview intact. `session/close`, declared as `sessionCapabilities.close`, cancels an active prompt and waits up to 10 seconds for it to end. It then drops the session and answers `{}`. A sidecar holds at most 16 sessions.
