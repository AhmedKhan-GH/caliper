---
kind: procedure
---

# Script Control

A training script that streams over `caliper.serve()` or `caliper.connect()` accepts live parameter changes, actions, pauses, and linked selections from viewers. Install the `caliper` Python package through [Installation](../introduction/installation.md), read the architecture in [Run Control](run-control.md), and see [MNIST](../examples/mnist.md) for a complete runnable script.

```mermaid
flowchart LR
    viewer["Viewer"] -->|control message| stream["Stream"]
    stream -->|queued request| step["caliper.step()"]
    step -->|params, actions, pause| loop["Training Step"]
```

Controls travel over the same WebSocket as views, so they work inside running scripts and active Jupyter notebook cells.

## Live Parameters

Call `caliper.param()` before training to register values that viewers can adjust while the MNIST `Net` trains. Read `.value` inside each step after the checkpoint:

```python
lr = caliper.param("lr", 1.0, min=1e-3, max=10.0, log=True, help="Adadelta rate")
clip_norm = caliper.param("clip_norm", 1.0, min=0.1, max=10.0)
use_clip = caliper.param("clip_grads", False)
```

Apply parameter values after `caliper.step(step_idx)` so every batch runs under one consistent configuration:

```python
caliper.step(step_idx)
for group in optimizer.param_groups:
    group["lr"] = lr.value
if use_clip.value:
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm.value)
```

The first value sets the control type: `float` or `int` makes a slider or numeric field, and `bool` makes a toggle. A `str` with `choices=` makes a menu. Call `lr.set(0.5)` to update a parameter from Python.

## Actions and Graceful Stop

Register zero-argument callables with `@caliper.action()` so viewers can trigger checkpoints or request a clean stop from the run bar:

```python
stop_requested = False

@caliper.action("save checkpoint", help="Save MNIST Net weights")
def save_checkpoint():
    torch.save(model.state_dict(), "mnist_net.pt")
    return "saved mnist_net.pt"

@caliper.action("stop run", help="Finish after the current batch")
def request_stop():
    global stop_requested
    stop_requested = True
    return "stopping after checkpoint"
```

Actions run on the training thread inside `caliper.step()` right after pending parameters apply. Check `if stop_requested: break` after `caliper.step()` to exit a custom loop cleanly. In managed runs started by the Caliper app (`CALIPER_RUN_DIR` set), `caliper.watch()` registers `caliper.checkpoint` and `caliper.stop` automatically. Invoking `caliper.stop` exits cleanly with `SystemExit(0)` at the next checkpoint.

## Checkpoints and Pausing

Call `caliper.step(step_idx)` once per batch on the training thread. When a viewer clicks **Pause** or **Step**, `caliper.step()` flushes current-step snapshots and waits. The wait ends when the viewer resumes, steps, closes the server, or disconnects for 10 seconds. Note that `caliper.watch(model, optimizer)` calls `caliper.step()` automatically via an optimizer step pre-hook, so do not call `caliper.step()` manually alongside `caliper.watch(model, optimizer)`.

A script can also pause itself at the next checkpoint, for example when the MNIST loss becomes non-finite:

```python
if not torch.isfinite(loss):
    caliper.pause()
```

While paused inside `caliper.step()`, viewers can still change parameters and run actions before clicking **Resume**.

## Linked Selection and Callbacks

Share an item space across views with `caliper.items()` and `items=`. Selecting digits in the 3-D `fc1` embedding then highlights the same rows in a predictions heatmap and opens a details table:

```python
eval_space = caliper.items("eval", details={"digit": probe_y})

caliper.points(hidden @ proj, probe_y, "embedding", classes=10, items="eval")
caliper.show(probe_logits.softmax(1), "predictions", items="eval")
```

To react to viewer selections in Python while training runs, read `eval_space.selection` or register a server event callback with `server.on_event()` (or `widget.on_select()` in a notebook):

```python
def on_viewer_event(event):
    if event["type"] == "select":
        print("selected items:", event["detail"].get("items", []))

server.on_event(on_viewer_event)
```

Event callbacks run on the network pump thread and must not mutate model tensors in place. For notebook layouts, display `caliper.controls()` above view widgets inside `ipywidgets.VBox`.

## Control Permissions

Every local viewer with the session token of `caliper.serve()` can control the script unless you start the server with `caliper.serve(control=False)`. When a script streams to a `caliper serve` hub with `caliper.connect()`, the hub forwards controls only when started with `--allow-control` ([Hub Setup](stream-links.md#controls-and-selections)). Viewers can only adjust registered parameters within bounds and invoke registered actions by name. Full call signatures live in [Run Control Calls](run-control-calls.md).
