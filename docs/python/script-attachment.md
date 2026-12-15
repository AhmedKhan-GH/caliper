---
kind: procedure
---

# Caliper Viewer Attachment

A viewer attaches to an active Python script or notebook, displays its live views, and detaches while the script trains. Install Caliper Py and optional notebook dependencies through [Installation](../introduction/installation.md).

```mermaid
sequenceDiagram
    participant S as Script
    participant F as Session File
    participant V as Viewer
    S->>F: write file at first call
    V->>F: list sessions
    F-->>V: session token
    V->>S: attach and write heartbeat
    S-->>V: snapshots in shared memory
    V->>S: detach and clear heartbeat
    S->>F: remove file at close
```

Local attachment uses shared memory on macOS Metal, while in-process windows and notebook widgets provide self-contained views inside the script or Jupyter interface.

## Session List

A local producer writes a JSON file in the `live/` directory of the Caliper data folder ([Folders and Environment](../reference/folders-and-environment.md)). The data folder defaults to the app-data folder and follows `$CALIPER_DATA_DIR` when set. Session tokens take the form `clp-41222-9f03ab`.

```sh
ls ~/Library/Application\ Support/Caliper/live/
```

If a script sets `CALIPER_DATA_DIR`, pass `--data-dir` to Caliper Viewer (`caliper-viewer`) or set it for Caliper App. Inside Python, `caliper.session()` returns the open session object, and another process can list active sessions and prune stale ones:

```python
from caliper import live

for entry in live.list_sessions():
    print(entry["pid"], entry["script"], entry["session"], entry["view_count"])
```

Each entry also includes `alive`, `protocol`, `compatible`, `start_unix_ms`, `viewer_pid`, and `path`. Use `path` to find the file. Two Linux sessions can report the same PID. When the PID matches more than one session, select a row or use the session token. The viewer skips records from a different `/dev/shm` mount and leaves them for a viewer that can check the owner.

## Caliper App Attachment

1. Open the Caliper App landing screen and press `F4`, or click `F4 Attach Session` in the Projects section.
2. Highlight a live session or stream row with the arrow keys and press Enter, or click `⏎ Attach`.

The Sessions section lists both shared-memory sessions and local `caliper.serve()` streams ([Caliper Viewer](viewer.md#session-list)). Rows that cannot attach appear dimmed with `⏎ Attach` disabled. For a stream from another data directory or a hub, follow [Network Streams](stream-links.md).

To attach automatically at app launch, set `CALIPER_AUTOATTACH=<pid>`:

```sh
CALIPER_AUTOATTACH=41222 CALIPER_WINDOW_SIZE=1440x900 caliper
```

## Standalone Caliper Viewer

The Caliper Viewer binary (`caliper-viewer`) ships inside the package, and `caliper.live.viewer_executable()` returns its path (`$CALIPER_VIEWER` overrides it). Without flags, `caliper-viewer` opens a session picker window. With `--session <token>`, it attaches at once and exits with status 2 if no session matches:

```sh
caliper-viewer --session clp-41222-9f03ab
```

To launch `caliper-viewer` directly from Python in its own process group, call `caliper.session(auto_launch=True)`. `Ctrl-C` then does not close it:

```python
sess = caliper.session(auto_launch=True)
sess.wait_attached(15.0)
```

## In-Process Window

Call `caliper.window()` before training to open a Metal window inside the Python process. Because macOS sends window events only to the main thread, run training on a worker thread with `caliper.run()`. Call `caliper.spin()` afterward to hold the window open:

```python
caliper.window(1280, 800, title="caliper: mnist")
result = caliper.run(train, model, optimizer, train_loader)
caliper.spin(3.0)
```

A process can open at most one in-process window. See [MNIST](../examples/mnist.md) for a script that switches between `window`, `app`, and `attach` modes from the command line.

## Notebook Widgets

Inside JupyterLab or VS Code notebooks (with the `caliper[notebook]` extra from [Installation](../introduction/installation.md)), `caliper.widget()` and `caliper.controls()` embed live views directly in cell outputs. Each widget connects straight to the loopback WebSocket of `caliper.serve()` and continues updating while a training cell runs:

```python
from ipywidgets import HBox, VBox

loss_w = caliper.widget("loss", "series", height=220)
filters_w = caliper.widget("conv1.filters", "heatmap", height=280)
emb_w = caliper.widget("embedding", "points", height=280)
VBox([caliper.controls(), loss_w, HBox([filters_w, emb_w])])
```

If no server runs yet, `caliper.widget()` or `caliper.controls()` starts `caliper.serve()` automatically. Open the printed URL in a Caliper JS tab at the same time. Call `caliper.session(script_name="mnist_notebook")` to attach Caliper App to the same kernel as well.

Read interactive selections or request a different data view from Python using widget traits:

```python
print(emb_w.selection)
filters_w.data_view = {"index": {"filter": 3}}
```

Because Jupyter delivers widget traits between cell executions, `emb_w.selection` updates after a running cell finishes. To read selections while a cell runs, register an item space with `caliper.items()` and read `space.selection` ([Script Control](script-control.md)). Call `server.close()` when finished to stop the stream server.

## Detachment

Press `⌘D Detach` on the Caliper App live page or click **Detach** in Caliper Viewer. Detachment drops views, releases shared-memory slot claims, clears the heartbeat, or closes the stream socket. The training script stops snapshots at once and continues training.

In Caliper App, `esc Home` keeps the session attached while you inspect blueprints or Instruments, and `F5 Live page` returns to the views. Attaching another session detaches the current one. Series views keep prior values across detach and reattach, but values logged while no viewer attaches are not recorded on shared-memory sessions.

## Troubleshooting

| Symptom | Cause | Remedy |
|---|---|---|
| `attach failed` in the Event Log | Another viewer holds the session, the session closed, or Metal is inactive | Detach the active viewer or select another session |
| `caliper-viewer` exits with status 2 | No session matches the token | Check the token and `CALIPER_DATA_DIR` in the session list |
| Session missing from list | Script and viewer use different `CALIPER_DATA_DIR` values | Start the viewer with the same data directory |
| `Attach` button disabled | Row state is `viewed by <pid>`, `closing`, or `protocol vN` | Check state meanings in [Caliper Viewer](viewer.md#session-list) |
| `widget.selection` stays empty during training | Jupyter syncs widget traits only between cells | Wait for cell completion or read `ItemSpace.selection` |

Shared-memory attachment works only on macOS with Metal, on the local host, for the same user, with one viewer per session ([Live Sessions](live-streaming.md#limits)). Notebook widgets and Caliper JS connect to `127.0.0.1`, so the browser must run on the same host as the kernel.
