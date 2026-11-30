# Caliper Web Elements

Caliper Web (`web/`) defines three custom elements: `<caliper-view>`, `<caliper-controls>`, and `<caliper-replay>`. The browser page that `caliper.serve()` serves, the `caliper serve --assets` hub page, and the notebook widgets of Caliper Python use `<caliper-view>` and `<caliper-controls>`. Both live elements read a [Caliper Wire Protocol](../reference/wire-protocol.md) stream, and elements with the same `src` on one page share one WebSocket. The module `caliper-view.js` registers `<caliper-view>` and `<caliper-controls>` and exports `CaliperView`, `CaliperControls`, `connect`, `parseRecording`, and `ReplaySource`. The module `web/docs-embed/caliper-replay.js` registers `<caliper-replay>` and `<caliper-view>` for static `.calrec` recordings. The `web/` package uses the Apache 2.0 license, like the core.

See [Live View Pages](live-page-embed.md), [Recording Replay](recording-replay.md), [Hub Streams](hub-streaming.md), and [WebGPU and Renderers](webgpu-and-renderers.md) for task guides and renderer details.

```html
<script type="module" src="http://127.0.0.1:7341/caliper-view.js"></script>
<caliper-controls src="ws://127.0.0.1:7341/v3/stream?token=..."></caliper-controls>
<caliper-view src="ws://127.0.0.1:7341/v3/stream?token=..." view="embedding" link details></caliper-view>
```

## `<caliper-view>`

One live view of the stream. It has a header and a drawing area. The header shows the name of the view, its data view picker, a line about the view, the run state, its toggles and a status dot. Two renderers draw the area: Caliper's own views compiled to WebAssembly, which draw with WebGPU and are the only WebGPU drawing in the page, and the views of the element itself, written in TypeScript, which draw with Canvas 2D. [Renderer Selection](#renderer-selection) says which one draws a view. The header, the gestures, the events and the highlights are the same with both.

### Attributes

| Attribute | Meaning |
|---|---|
| `src` | The stream's `ws://` URL with the session token (`session=<id>` selects a hub session), or a static `.calrec` recording URL |
| `view` | The view's name. Several series share one plate when the names are separated by commas |
| `kind` | `heatmap`, `image`, `points`, `series`, `histogram`, or `scene`. Without it, the kind comes from the stream. Only the WebAssembly views draw a scene (the wire protocol `version 3.2` draft) on WebGPU. Where they cannot draw it, the plate shows a notice in its place |
| `height` | The element's height in CSS pixels, header included. Default 320 (also configurable through `--caliper-view-height`) |
| `renderer` | `auto` (the default), `wasm` or `ts`: which renderer draws the view, as [Renderer Selection](#renderer-selection) describes |
| `run-controls` | The header shows Pause or Resume and Step beside the run state if the producer has [controls](../reference/run-control-messages.md#controls) |
| `link` | [Linked selection](../reference/linked-selection-messages.md#linked-selection): The view sends a selection with its item space and items. It also draws the producer's selections when one of its axes carries their space |
| `details` | With `link`, the details of a selection made in this view show under it, with one row per item |
| `wasm-base` | Folder URL that holds `caliper-views-loader.js`, `caliper-views.js`, and `caliper-views.wasm`. Defaults to the stream origin or recording folder |
| `no-scrubber` | Hides the built-in Play button and step slider when `src` or `source` points to a multi-step `.calrec` recording |

The header shows the run state, such as `running` or `paused at 1200`, when the producer announces a state other than `none`. This is true with or without `run-controls`. Pause, Resume and Step are disabled, with the reason as their tooltip, in three cases: the server does not let this viewer control the run, the session has ended, or the script has not reached a checkpoint yet.

A linked selection draws the selected points over the other points, which are dimmed. In a heatmap or image, it marks the rows or columns of a selected item with a band, an outline and a bar at the edge of the image. In a series, it puts markers on the selected steps.

The header has three toggles: `log` for a series or a histogram, `follow` for a series, and `rotate` for 3-D points. `rotate` is off until the user presses it. It turns the view slowly about its vertical axis, and any drag in the view stops it.

Both renderers draw 3-D points inside a box around the data. The edges of the box are a wireframe with tick labels. One edge of each axis also shows the name of the axis. A faint grid lies on the floor, the face across the vertical axis that is behind the data. The renderer draws the back edges and the grid behind the points, and the other edges and the labels in front of them. Nearer points look larger, within a factor of 0.5 to 2 of their size at the target of the camera. Points behind the target look dimmer in proportion to their distance, down to half their brightness at the far side of the data, and keep their hue. Selected points keep their full color. The camera starts at the same three-quarter view in both renderers, fitted to the data, and a double click returns to it. 2-D points have no box, cues or `rotate`.

### Renderer Selection

The element decides once the kind of the view is known. With `renderer="auto"`, the default, the WebAssembly views draw the view when the server of the stream serves their loader, the loader lists the kind of the view and the WebGPU of the browser gives an adapter. With `renderer="wasm"`, the WebAssembly views draw the kinds their loader lists, whatever the adapter.

In every other case the views of the element draw with Canvas 2D. This happens with `renderer="ts"`, in a browser without WebGPU or without an adapter, when the server has no loader or the loader does not list the kind, for a stream given through the `source` property, for several series in one plate, and when the WebAssembly views fail to mount.

The element views have no WebGPU path. Thus they draw a heatmap, an image, or a point cloud at Canvas 2D speed even in a browser with WebGPU. They do not draw scenes (see `kind`).

### Stream Reconnection

If the WebSocket connection drops or fails to open, `<caliper-view>` retries indefinitely with exponential backoff from 0.5 seconds to a 30-second cap. Reconnection stops only when the server sends a final close code, when the session sends `BYE`, or when the client closes. While reconnection runs, the status dot changes to `reconnecting`, and the header shows `Reconnecting` beside a `Retry` button. A drawn view keeps its last canvas visible while an empty view shows `Reconnecting to stream…`. Click `Retry` or call `retry()` to cancel the current backoff timer and open a fresh connection at once.

### Properties and Methods

| Member | Meaning |
|---|---|
| `source` | A stream client to read from instead of the socket named by `src` |
| `dataView` | The resolved data view of the view. If you set it, the view asks the producer for another data view, as the picker does |
| `renderer` | What draws the view: `wasm` for the WebAssembly views, `canvas2d` for the views of the element |
| `pause()`, `resume()`, `step(n = 1)` | Send the control and resolve with the reply of the producer, or with null if this viewer may not control the run |
| `retry()` | Cancels the active reconnect timer and opens a fresh socket at once |
| `resetView()` | Returns a WebAssembly view to its initial camera fit, axis state, and empty selection. Returns `false` on Canvas 2D |
| `settled()` | Resolves once pending drawing is done |
| `debugState()` | Read-only state for tests |

### Events

| Event | `detail` |
|---|---|
| `caliper-select` | A selection made in this view: `{"view", "type": "select", "detail"}`, the detail the producer receives |
| `caliper-dataview` | The data view the user picked in the header |
| `caliper-selection` | A SELECTION from the producer for an item space this view carries, or one made in this view: the message's `space`, `items`, `truncated`, `view`, `details` and `details_error` |
| `caliper-reply` | A CONTROL_REPLY to a control this element sent |

## `<caliper-controls>`

The controls of the session: the run state with Pause or Resume and Step, every parameter the script registered and every action. A `number` or `integer` parameter with a range shows a slider and a field for an exact value. The slider uses a log scale if the parameter says so. A parameter without a range shows the field only. A `boolean` shows a toggle, a `choice` shows a menu, and a `text` parameter shows a text area (up to 4,096 UTF-8 bytes, where Return submits and Shift+Return inserts a new line). An action shows a button and its last result. The button is marked busy while the action is queued or running. The controls travel on the WebSocket of the stream, so they work while a notebook cell runs.

A change is sent as CONTROL. The control then shows the value it asked for, marked `sending`, until the CONTROLS of the producer shows the value as pending (marked `at the next step`) or applied. As a result, every viewer shows what the producer holds. While the user drags a slider, the value goes out at most 30 times a second and ends with the value where the drag stops. Every control is disabled, with the reason as its tooltip, when this viewer may not control the run.

### Attributes

| Attribute | Meaning |
|---|---|
| `src` | The stream's `ws://` URL, with the session token |
| `height` | The largest height of the panel in CSS pixels. The panel scrolls beyond it |

### Properties and Methods

| Member | Meaning |
|---|---|
| `source` | A stream client to read from instead of the socket named by `src` |
| `controls` | The latest CONTROLS of the session, or null |
| `setParam(name, value)` | Sets a parameter and resolves with the reply, which includes the value after clamping, or with null |
| `runAction(name)` | Runs an action and resolves with its result after the reply `queued`, or with null |
| `pause()`, `resume()`, `step(n = 1)` | As on `caliper-view` |
| `debugState()` | Read-only state for tests |

### Events

| Event | `detail` |
|---|---|
| `caliper-controls-change` | The run state, a parameter or an action changed. The value is the CONTROLS message, or null if the session has none |
| `caliper-reply` | A CONTROL_REPLY to a control this element sent, `queued` included |

## `<caliper-replay>`

Static replay shell for a recorded Caliper run (`.calrec`) with no server and no WebSocket. The bundle `web/docs-embed/caliper-replay.js` registers `<caliper-replay>` and `<caliper-view>`, and exports `CaliperReplay`, `defineReplay`, `CaliperView`, and `ReplaySource`. `<caliper-replay>` checks WebGPU availability first and loads the recording and WebAssembly views in parallel. It then renders a transport bar (Play or Pause, Reset, step slider, and step label) above a grid of `<caliper-view>` plates. If WebGPU or the WebAssembly module cannot run, the element displays a notice above the fallback screenshot. It also falls back if any plate fails to start within 30 seconds of visible time. See [Recording Replay](recording-replay.md) for setup and fallback details.

### Replay Attributes

| Attribute | Meaning |
|---|---|
| `src` | Path to the `.calrec` recording file, resolved relative to the page |
| `wasm-base` | Folder URL of `caliper-views-loader.js`, `caliper-views.js`, and `caliper-views.wasm`. Defaults to the folder of `caliper-replay.js` |
| `views` | Comma-separated list of view names to render in order. Without it, every supported view in the recording renders in recording order |
| `height` | Height of each view plate in CSS pixels. Default `280`, minimum `160` |
| `step` | Initial step shown on load: `first` (default), `last`, or a numeric step value |
| `fallback` | Path to a static screenshot image shown when WebGPU or the WebAssembly bundle cannot run |
| `alt` | Alternative text for the fallback image. Default `Recorded Caliper run` |
| `fallback-text` | Custom notice text that replaces the default fallback cause message |

### Replay Properties and Methods

| Member | Meaning |
|---|---|
| `source` | Active `ReplaySource` instance once live replay starts, or `null` |
| `play()`, `pause()` | Start or pause step playback (one recorded step per display frame) |
| `reset()` | Pause playback, return to the first step, and reset every plate camera, axis fit, and selection |
| `seekIndex(index)` | Move the replay cursor to step array index `0..steps.length - 1` |
| `seekStep(step)` | Move the replay cursor to the latest recorded step at or before `step` |
| `debugState()` | Read-only state for tests (`mode`, `reason`, `steps`, `stepIndex`, `currentStep`, `playing`, `readyMs`, `fallbackShown`, `views`) |

## Viewer Page and Widgets

The Caliper Web browser page shows a `<caliper-controls>` panel above its grid when the producer announces a run state, parameter, or action. The page gives every view `link` and `details`. When the shared socket drops, the page header shows `reconnecting` beside a `Retry` button that opens a fresh connection at once. The notebook widget of `caliper.widget()` (`caliper-widget.js`) is a `<caliper-view>` with `link`, `details`, and `run-controls`. The module `caliper-controls-widget.js` is the `anywidget` module of a controls panel, with the traits `src` and `height`.
