---
kind: reference
figure: none
---

# Caliper Viewer

Caliper App and Caliper Viewer (`caliper-viewer`) attach to a live session or a stream and show its views, with the options, states, and displays below.

## Linux Desktop Viewer

The native Linux desktop build includes `caliper-viewer` when it has the Vulkan desktop backend. The viewer uses a CUDA device and the Vulkan device that matches it. Run `caliper-viewer` on a desktop to open the session list. Pass `--session` or `--url` to attach at startup. Use `--headless` with either attach option to run the offscreen canvas without a display server.

The Python install component of a desktop build puts the viewer in `caliper/bin/caliper-viewer`. The Linux desktop wheel uses the same path. After the native build, run this command from the repository root. Adjust the executable path to match your native build directory. The desktop wheel uses a separate build directory because CMake keeps the executable path in its cache.

```sh
uv build --wheel --python 3.12 \
  --config-setting 'build-dir=build/desktop/{wheel_tag}' \
  --config-setting cmake.define.CALIPER_VIEWER_EXECUTABLE="$PWD/build/linux/caliper-viewer"
```

## Options

`caliper-viewer` takes these options. An attach that fails ends with exit status 2.

| Option | Effect |
|---|---|
| `--session <token>` | Attach to this session at once |
| `--url <link>` | Attach to a network stream by its link ([Network Streams](stream-links.md)) |
| `--data-dir <root>` | Session-file root, `$CALIPER_DATA_DIR` by default, then the app-data folder |
| `--exit-after <s>` | Close the viewer after `s` seconds |
| `--size <w>x<h>` | Window size in points or offscreen canvas size in pixels. The default is 1280x800 |
| `--stats` | Print a stats line to stderr each 2 s. The line includes fps, updates, dropped counts, renderer statistics, memory use, and the timing data below. See [Copy Counters and Frame Statistics](../instruments/rendering.md#copy-counters-and-frame-statistics). |
| `--latency-log <file>` | Write each shared-memory latency sample as `t_ns lat_ms` on one line. This option also sets `--stats`. |
| `--headless` | Use an offscreen canvas and no window, for CI and tests. It needs `--session` or `--url`, and prints one `received` line for each view when it exits |
| `--dump-dir <dir>` | With `--headless`, write the pixels or values of each view to `<dir>` when its sequence number changes |

Create the dump directory before you start the viewer. The viewer uses the percent-encoded view name as the stem for the data and JSON files. It keeps the unreserved characters from RFC 3986 section 2.3, so `ramp` stays `ramp` and `/` becomes `%2F`. The JSON file records the sequence number and stores the encoded data filename in the `file` field. Texture data uses RGBA8 and series and histogram data use 32-bit floats. When the headless viewer exits, it prints the session status and the last sequence number of each view to stderr.

On Linux, the stats line reports resident memory in `rss_mb` and uses `-1` for `footprint_mb`.

## Session List

The Sessions section of Caliper App and the "Live sessions" window of Caliper Viewer list the sessions and relist them each second. The app lists the newest first, with the script, the PID, the start time (clock time and how long ago), the state and the view names of each. The viewer window shows the script, the PID, the start time, the number of views, the state and an **Attach** button. The app also lists the streams of this computer with the state `stream`, as [Network Streams](stream-links.md#stream-listing) shows. A row that cannot attach is faint in the app, and `⏎ Attach` is off with the reason beside it.

| State | Meaning | Attach |
|---|---|---|
| running | The script runs and no viewer is attached | On |
| starting | The session file exists but the shared memory is not ready | On, and the viewer waits |
| viewed by `<pid>` | One more viewer holds the session | Off |
| closing | The script closes the session | Off |
| protocol v`N` | A Caliper version that is not compatible wrote it | Off |
| attached | The app is attached, and Enter opens its live page | Not applicable |
| stream | A script that streams listens on this computer | On |

## Display

### Live Page

The live page of Caliper App has four parts.

| Part | Shows |
|---|---|
| Bar | `esc Home`, `⌘D Detach`, the script name and its state |
| Run bar | For a stream only: run state, Pause or Resume, Step, parameters and actions |
| Views | One window for each view on a grid |
| Status bar | Backend and GPU, pid of the script, number of views, frame rate, and session timing |

The state in the bar is a filled, breathing diamond and `live` while the script runs. It is `waiting for the session to start` before that, and an outlined diamond and `SESSION ENDED` after the script stops. The grid fills the page and lays itself out again when the page narrows. The layout of the windows that you move, resize or dock is kept in `imgui.ini`.

The window title is `Caliper - <script> (pid <pid>)`, with ` - session ended` added after the script stops. The page draws at up to 60 fps, as Caliper Viewer does, for each display refresh rate. Activity on the landing screen logs `attached`, `session ended` and `detached` with the script and its pid. It logs `attach failed` with the reason when a session refuses the app, because one more viewer holds it, it closed, or the renderer is not Metal.

### Status Window

The window title of Caliper Viewer is `Caliper Viewer: <script> (<pid>)` while attached, with ` - starting` or ` - session ended` added when that applies. One window for each view shows the live data. A status window in the bottom-right corner has these lines.

| Line | Content |
|---|---|
| Header | Script, pid and session token |
| State | "running", "waiting for the session to start", or "SESSION ENDED: the script is gone; showing the last frames received" |
| Frames | Frame count, fps and number of views |
| Counters | Updates applied, snapshots skipped because a newer one came first, and refused updates |
| Session timing | Step-to-screen median and p95 for shared memory, or round-trip time for a network stream |
| Per view | Name, kind, last sequence number, shared-memory latency, `dropped@client` and the error of a refused update |
| Controls | For a stream: the run bar and the details of the selection |
| Buttons | **Detach** and **Pause** or **Resume** |

The value `dropped@client` counts the snapshots that the script dropped because it had no free slot. The **Pause** button freezes the display only. The snapshots continue to come and the viewer drops them, and thus the training does not slow down. To hold the training loop, use Pause in the run bar.

### Session Timing

For a shared-memory session, the app status bar shows the last second's median step-to-screen latency. Caliper Viewer reports a median, p95, and maximum for each `--stats` interval.

For a network stream, the app status bar and the viewer status window show the latest round-trip time (RTT). The viewer's `--stats` line reports it as `rtt_ms`. On each connection, the value first appears after a PONG with the PING's nonce. The viewer sends a PING after WELCOME and every 10 seconds, even during data transfer.

The viewer measures from the PING send to the matching PONG on its own monotonic clock. This application measurement includes time at both endpoints and in the SSH tunnel when one is in use. If the viewer connects to a hub, the hub answers the probe. The viewer hides the RTT when the producer session ends, even if the hub stays connected. See [RFC 2681, Section 2.6](https://www.rfc-editor.org/rfc/rfc2681.html#section-2.6).

### View Windows

Each view has its own window on a grid that fills the page. The windows come in the order in which the views appear. The grid lays itself out again when the page changes size or when a view is added. It gives each view at least 340 by 240 points when the page has room. A window that you move, resize or dock keeps its place.

The header of a window shows the name of the view on the left and a short summary on the right. The summaries are `64×32  -0.53 … 0.57` for a heatmap, `64 points  2-D  values` for points, `457 steps  last 0.0263` for a series and `32 bins  -0.53 … 0.57  n 2048` for a histogram. The header also has tools: `pause` for all views, `log` for a series or a histogram, `follow` for a series and `rotate` for 3-D points. A dot shows the state of the stream. It is bronze while the stream is live and the view has data, an outline while the view waits for its first data, and grey after the script stops.

With `CALIPER_VIEWS_DEBUG=1`, a line under each header also shows the diagnostics of the view. The line has the size, the renderer path, the sequence number, the update count, and the number of snapshots skipped during a pause. For shared memory, it also shows the step-to-screen latency.

| View | Display | Input | Hover |
|---|---|---|---|
| Heatmap | Fills its plot area, with a colorbar beside it | Drag pans, wheel zooms, double click fits | Row, column and value |
| Image | Keeps equal aspect | Same as a heatmap | Row, column and RGBA value |
| Points, 3-D | Points in a box with tick labels on three edges and a faint floor grid. Nearer points are larger. Points behind the target of the camera are dimmer. | Left or right drag orbits. Middle drag or shift+drag pans. Wheel zooms. Double click or the F key fits the default three-quarter view. `rotate` turns the view until a drag. | Nearest point: index, position and label |
| Points, 2-D | Points on a plane | Drag pans. Wheel zooms about the cursor. | Same as 3-D |
| Series | A line over the append index, with the latest value printed | None | Step and value |
| Histogram | Bars at the bin centers | None | Bin range and count |

A heatmap and an image have axes of the source row and column indices. The axes carry the names of the dims as titles, and they follow a pan or a zoom. A heatmap cell uses nearest sampling when it covers a pixel, and thus each cell stays a cell.

The hover value of a heatmap comes from the shared slot. As a result, it can come from a newer snapshot than the pixels under the cursor. The `pause` tool reads `paused` in bronze until a click ends the pause. When the display resumes, the newest snapshot shows again.

### Scene Windows

A scene of `caliper.scene` ([Scene Calls](scene-calls.md)) reaches the app and Caliper Viewer on a stream, never through a shared-memory session. The viewer announces the `scenes` capability of [Caliper Net 3.2](../reference/wire-protocol-3-2.md), so the script lists its scenes and sends their messages. The window of a scene shows the scene drawn on the GPU: its batches of points, lines and meshes, with depth, under an orbit camera about the up axis of the scene. The camera frames the scene once, when the scene first has bounds. The entity transforms and the class table of a scene are not drawn yet, and the window lists each in its notes.

| Input | Effect |
|---|---|
| Drag | Orbits around the target |
| Right, middle, alt or ctrl drag | Pans |
| Wheel | Zooms |
| F, or a double click | Frames the scene again, at the angles that the camera has |
| `Y up` and `Z up` in the header, or U | Switches the axis that the orbit keeps upright, for a 3-D scene only |
| `display` in the header | Shows or hides the scale bar, or resets the view to the `up` of the scene |

The switch changes only the camera, and the script is told nothing. A third segment shows the own axis of the scene when it is neither y nor z. The scale bar in the bottom-right corner of the picture reads a round length in the `units` of the scene, such as "0.5 m at target". In 3-D it holds at the target of the orbit, the center of the picture. The window keeps its mode and its scale bar option when the scene goes and comes back.

The header says how many entities hold batches, how many items they hold (points, line segments and triangles), the bytes that the latest updates copied and the GPU time of the latest frame, for example `4 entities  3,242 items  copied 64.5 KB  gpu 0.21 ms`. Each array arrives as bytes on the stream and is copied once into a GPU buffer, and thus the header says `copied`. The drawing reads that buffer in place. A part that this viewer does not build yet, such as arrows or boxes, is ignored, and a line under the header says so. The scene is drawn again only when the scene, the camera or the size of the window changes.

A viewer that attaches late receives the state of the scene: its static items and the newest batch of each other entity part that the script still holds. Pause holds the messages of a scene until Resume, and the scene then shows the newest state.

## Stream Controls

### View Pickers

A view of a stream can offer more than it draws by default. It can have several sources, such as the layers of a model. It can also have dimensions that its kind does not draw, such as the heads of an attention map ([Data Views](../reference/data-view-messages.md#data-views)). In the app and in Caliper Viewer, such a view has a picker under its header, as in Caliper Web. The picker has a menu of the sources when the view has several. It has a menu for each dimension, which keeps the dimension (`all`), reduces it (`mean`, `sum`, `max`, `min` or `norm`), or picks one index. A field of more than 256 positions uses the index pick.

A heatmap that keeps three dimensions shows the first one as a mosaic of tiles. A view with nothing to choose has no picker. A choice goes to the script at once. The script calculates the new data view on its device, and only the result travels. The menus then show the data view that the script resolved, and thus a choice that the script refused or clamped returns to what the script shows. A shared-memory session offers no choices.

### Run Bar

A script on Caliper Net wire protocol version 3.1 can take controls from its viewers. It calls a checkpoint one time for each training step with `caliper.step()`. It can register parameters and actions, and it can declare which axes of its views index the same items, such as the samples of a test set ([Controls](../reference/run-control-messages.md#controls) and [Item Spaces](../reference/linked-selection-messages.md#item-spaces)). The live page of the app and Caliper Viewer show these for a stream. A shared-memory session has no channel back to the script, and thus its page has no run bar.

The run bar is under the page bar and above the views.

| Part | Shows and does |
|---|---|
| Run state | `running`, `pausing`, `paused at step N`, `stepping, N left`, `finished at step N` or `no checkpoint yet` |
| Pause, Resume | Pause holds the training loop at its next checkpoint, and Resume releases it |
| Step | Runs one step and pauses again |
| Parameters | One control for each registered parameter, by its type |
| Actions | One button for each registered action, then `queued` or `running`, and the result for 15 s after it ends, or `FAILED:` and the reason |
| Right edge | The last refused request and its reason for 10 s, or the reason why the controls are off |

Paused and finished runs name their current step. The script sends its run state when the state changes, not at each step, and thus the bar does not know the current step of a running loop. A parameter with a number or an integer with a range is a slider, on a log scale if the script asks for one, with a field beside it that shows and takes the exact value. A parameter without a range is a field, a boolean is a box and a choice is a menu.

A value that you set shows at once with the mark `pending`. The script reads a new value at its next checkpoint. The mark stays until a CONTROLS message that the script sent after its reply carries the value. A value out of range comes back clamped. A refused value returns to the value of the script, with the reason at the right edge. While you drag a slider, at most 30 values each second go to the script, and the value where the drag stops always goes last.

The page logs each change to standard error, one `[live]` line each, in Caliper Viewer as well as in the app:

```text
[live] run paused at step 165
[live] param lr = 0.02
[live] save: saved at step 165
[live] controls off: the server does not let this viewer control (a hub needs --allow-control)
```

In Caliper Viewer, the same run bar and details are in the status window, in the style of ImGui.

### Selection

Shift-drag across a view to select. A selection is rows of a heatmap or an image, a range of steps of a series, or the points inside the lasso of an embedding. When the selected axis indexes an item space, the viewer sends the selection to the script with the item ids. The script shares it with all viewers of the session.

Each view whose axis indexes the same space then shows the selection. The selected points show over the dimmed rest, with their count. The selected rows or columns of a heatmap or an image have a bronze outline, in each cell of a mosaic. A series has markers on the selected steps. Thus a selection of units in one weight matrix marks the same units in the next matrix and in an embedding of them. A selection is not a control, and every viewer can select, with or without `--allow-control`.

When the script gives details for the space, such as a few fields of each selected sample, a Selection pane opens at the right of the page. It has one row for each selected item, for the first 32, under the name of the item space. It closes when the selection is clear. If the details failed, the pane gives the reason.

## Session End

The viewer keeps its last frames on the screen when the script stops. In Caliper Viewer, the title gets "session ended", and the status window shows "SESSION ENDED" until you detach or close it. Caliper App shows `SESSION ENDED` in the bar of its live page, `session ended` in its status bar and title, and a `session ended` row in Activity. A killed script, with SIGKILL or a crash, looks the same in the viewer and in the app.

The app stays attached to the ended session on any page until you detach or attach a different session. Then the landing command bar shows an outlined diamond and `SESSION ENDED` beside the script. The `live:` sources of the session keep their last data, and thus a blueprint over them shows the last values of the run.

## Security

The run bar shows the run state, the parameters and the actions to all viewers. It changes them only when all of these conditions are true. If one is not true, all controls are off and the bar gives the reason:

- The server lets this viewer control. The `caliper.serve()` of a script does, unless it refuses controls. A hub does only when it starts with `--allow-control`, either as `caliper serve --allow-control` or as the `--api` stream of the app with `--allow-control` ([Hub Setup](stream-links.md#hub-setup)).
- The script takes controls, because it announced them.
- The session is live. The controls of an ended session stay visible and are off.

Before the first checkpoint of the script, Pause, Step and the actions are off with `the script has called no checkpoint yet`. A parameter can already change, and the script reads it at once. The stream carries only these requests and never a command to the app or the computer.
