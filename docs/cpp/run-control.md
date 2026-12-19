---
kind: concept
---

# Run Control

Run control lets attached viewers pause a C++ loop, advance single steps, adjust typed parameters, and run named actions. It also links item selections across views. All control requests arrive over the Caliper Net wire protocol 3.2 and apply cleanly at explicit checkpoints on the worker thread.

```mermaid
flowchart LR
    viewer["Viewer"] -->|CONTROL message| pump["Session Pump Thread"]
    pump -->|queue update| state["ControlsState"]
    state -->|apply at checkpoint| step["Session::step()"]
    step -->|params, actions, pause| loop["C++ Worker Loop"]
```

Because the pump thread only queues viewer requests, your loop reads consistent parameter values throughout each iteration.

## Step Checkpoints

Call `session.step()` once per iteration at a safe boundary, such as right before an optimizer update. Pass an explicit step number or omit it to increment the counter by `1`.

When `step()` runs, it executes three phases in deterministic order:

1. Move every queued parameter value into its active value and increment each changed parameter version.
2. Execute queued actions in FIFO order on the worker thread. Send each return text or error back to viewers that wait.
3. If the run state is `RUN_PAUSING`, wait for earlier snapshots and series data to leave the producer, then enter `RUN_PAUSED`. After pause exits, run due GPU derive programs.

While paused inside `step()`, the checkpoint continues to apply new parameter edits and execute newly queued actions as soon as they arrive.

## Run State Machine

The control layer tracks five run states from startup to shutdown:

```mermaid
flowchart TD
    none["RUN_NONE (Before First step)"] -->|first step| run["RUN_RUNNING"]
    run -->|pause or Pause| pausing["RUN_PAUSING"]
    pausing -->|checkpoint waits| paused["RUN_PAUSED"]
    paused -->|resume or last route loss| run
    paused -->|Step N| stepping["RUN_STEPPING"]
    stepping -->|N reaches 0| pausing
```

Before the first `step()` call, the session sits in `RUN_NONE`. In that initial state, viewer `PAUSE` and `STEP` requests return `unsupported`, while viewer parameter edits take effect immediately with no queue stage.

Program code can also trigger a halt with `session.pause()`, which returns `true` when a network transport exists and schedules a pause at the next `step()`. Call `session.resume()` from another thread or an action to release the pause, and read `session.paused()` or `session.current_step()` to inspect run state.

### Pause Route Lifetime

By default, a route holds a pause when no controller is attached. A controller can reconnect and resume the run. The pause ends on explicit resume or removal of the last route. A call to `session.close()` also ends the pause.

The viewer shows “Waiting for data before pause.” with **Stop** while data waits. Stop sends `resume` and shows “Stop requested.” until its reply, then “Stopped.” The terminal reports “Waiting for a controller.” during controller absence and includes “Press CTRL+C to quit”.

By default, controller absence has no elapsed release limit. An explicit `session.set_release_grace_ms(ms)` call sets the grace for controller absence. Negative values become zero. A controller reconnection starts a new grace interval at the next absence. If the interval expires, the producer resumes and cancels any pending pause announcement.

## Parameters and Actions

`session.param(name, initial, opts)` registers up to 64 typed live parameters and returns a `ParamHandle<T>` for `double`, `int64_t`, `bool`, or `std::string`. String parameters with non-empty `ParamOptions::choices` appear as choice menus, while strings without choices appear as UTF-8 text fields up to 4,096 bytes.

| Method on `ParamHandle<T>` | Behavior |
|---|---|
| `value()` | Returns the active value used by the current step |
| `pending()` | Returns `std::optional<T>` with the queued viewer value before the next `step()` |
| `set(v)` | Validates, clamps, sets the active value immediately, clears `pending()`, and broadcasts |
| `version()` | Monotonic counter incremented on every active value change |
| `remove()` | Unregisters the parameter, promotes any queued value locally, and broadcasts |

Viewer edits clamp numbers to `[min, max]`, reject invalid types or out-of-set choices, and store the latest value in `pending()` once checkpoints start. Multiple edits before the next `step()` coalesce, and the newest value wins.

`session.action(name, fn, opts)` registers up to 64 zero-argument callables that return `void` or any string-convertible value. Viewers trigger actions only by registered name. Duplicate requests while an action waits in the queue coalesce onto one run. The return text (up to 1,024 UTF-8 bytes) goes to every viewer that waits. Exceptions caught inside an action return an error reply and never halt the loop.

## Linked Item Spaces

`session.items(name, opts)` registers up to 16 named item spaces that synchronize selection across views. Bind views to a space through `ShowOptions::items`, `ShowOptions::dim_items`, `PointsOptions::items`, `SeriesOptions::items`, or `OfferOptions::dim_items`.

Read the current sorted, deduplicated indices with `space.selection()`, update them from C++ with `space.select(ids)`, or clear them with `space.clear()`. Provide `ItemSpaceOptions::on_select` to react on the pump thread and `ItemSpaceOptions::details_json` to return a JSON details table for up to 32 selected items.

## Control Permissions

Control rules match Caliper Py across every transport:

| Transport | Default Control Policy | Configuration |
|---|---|---|
| `open_local()` | View-only (no control channel) | Add `serve()` or `connect()` |
| `serve()` | Allowed for loopback clients with token | Set `ServeOptions::control = false` |
| `connect()` to `caliper serve` | Denied (`forbidden`) by hub default | Start hub with `caliper serve --allow-control` |

Linked selection never mutates model state. As a result, viewers can select items even when control mutations are disabled.
