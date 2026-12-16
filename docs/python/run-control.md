---
kind: concept
---

# Run Control

Run control lets viewers pause a training script, step it one batch at a time, update registered parameters, invoke registered actions, and apply live model interventions without breaking step atomicity. Every control request travels over the Caliper Net wire protocol version 3.1 or 3.2 and takes effect only at explicit checkpoints on the training thread.

```mermaid
flowchart LR
    viewer["Viewer or Agent"] -->|CONTROL message| stream["WebSocket Stream"]
    stream -->|pending queue| step["caliper.step() Checkpoint"]
    step -->|apply params, actions, interventions| loop["Training Loop"]
    step -->|pause wait| loop
```

Because network threads enqueue requests without mutating model state, the training thread always executes a full step under consistent parameters and hooks.

## Checkpoint Semantics

`caliper.step()` defines the single synchronization boundary on the training thread. Call it once per training step between optimizer updates. When a script passes an optimizer to `caliper.watch(model, optimizer)`, Caliper attaches an optimizer step pre-hook that calls `caliper.step()` automatically before weights update. Such a script must not call `caliper.step()` a second time.

When no control request waits, `caliper.step()` increments its step counter, checks one `busy` flag, and returns in tens of nanoseconds ([Platform and Memory](../development/platform-and-memory.md#python-calls)). When pending work exists, the checkpoint runs in a deterministic order:

1. Apply every pending parameter update and increment each parameter version.
2. Apply pending intervention changes (install, update, or remove forward hooks).
3. Service pending interpretability requests if an `InterpretationService` is bound.
4. Drain queued actions one at a time in FIFO order on the training thread.
5. Enter the pause wait if the run state is pausing, after it runs the GPU programs of the held step and then flushes the snapshots of the current step.
6. Run due GPU derive programs after step control work completes.

While paused inside `caliper.step()`, the checkpoint continues to apply new parameter changes, interventions, and actions as they arrive. Before the first `caliper.step()` call of a script, parameters take effect immediately, while pause, single-step, and actions wait until the first checkpoint executes.

A finished managed run holds the weights from its last update. Call `caliper.finish()` before explicit cleanup if your script removes its watch. The app can evaluate the model at that step. The call also writes `kept/checkpoint-<step>.pt` after the last update to record the finished state. The Training Debugger adds run forks from this checkpoint, and `run.fork` refuses until then. The MNIST Stroke Evidence instrument binds stable `eval.single.*` sources and retains one evaluation per step for up to 64 steps. Batch evaluations from other instruments do not erase its history.

When a run finishes, a viewer gets the data of the final step before the finished state. When a run pauses, the programs of the held step run before the run announces the paused state, so a viewer that sees the paused state reads their output for that step. In a run without a pace, the last frame of a `show`, `points` or `histogram` view can be from a step before the last step, and the view shows the step of that frame.

## Parameters and Actions

`caliper.param()` registers a typed live value: `bool` (`boolean`), `int` (`integer`), `float` (`number`), or `str` with `choices` (`choice`), up to 64 parameters per script. When a viewer sends a new value, the control layer validates its type, clamps numbers to `[min, max]`, and stores the value in `Param._pending`. Multiple viewer updates before the next checkpoint coalesce so the newest value wins. At `caliper.step()`, pending values move atomically into `Param.value`, and every viewer receives an updated `CONTROLS` snapshot.

`caliper.action()` registers a zero-argument Python callable, up to 64 actions per script. Viewers trigger actions only by registered name and never send code or arguments. Duplicate requests for an action already waiting in the queue coalesce onto the same execution. Return values (truncated to 1,024 UTF-8 bytes) go back to every waiting viewer, while exceptions return an error reply and emit a `RuntimeWarning` without terminating the training loop. An unserviced action times out after 10 minutes.

## Run State Machine

`caliper._controls.Controls` tracks the state of the script.

```mermaid
stateDiagram-v2
    [*] --> no_checkpoint
    no_checkpoint --> running : first step()
    running --> pausing : Pause or pause()
    pausing --> paused : held step's programs ran
    paused --> running : Resume or last route loss
    paused --> stepping : Step N
    stepping --> pausing : N reaches 0
    paused --> [*] : caliper.stop or interrupt
    running --> finished : last managed update
    finished --> [*] : stop or app exit
    running --> [*] : caliper.stop or exit
```

- **`no_checkpoint` (`RUN_NONE`):** Initial state before the first `caliper.step()`.
- **`running` (`RUN_RUNNING`):** Normal execution where the producer publishes its current step number at most once per second while viewers connect.
- **`pausing` (`RUN_PAUSING`):** A viewer or `caliper.pause()` requested a halt. The next checkpoint runs the GPU programs of the held step, flushes pending views, and then enters `paused`. The run reads `pausing` until then.
- **`paused` (`RUN_PAUSED`):** The training thread waits on a condition variable while it still serves parameters, actions, and interventions.
- **`stepping` (`RUN_STEPPING`):** A viewer requested `N` single steps, and each checkpoint decrements `steps_left` and returns to `pausing` at zero.
- **`finished` (`RUN_FINISHED`)** keeps the final managed model available until the person stops the run or closes the app.

A route holds a pause when all controllers disconnect. A controller can reconnect and resume the run. The pause ends on explicit resume, loss of the last route, or `KeyboardInterrupt`. No elapsed limit applies.

The viewer shows “Waiting for data before pause.” with **Stop** while data waits. Stop sends `resume` and shows “Stop requested.” until its reply, then “Stopped.” The producer reports device copy and controller waits on the terminal status stream, with “Press CTRL+C to quit”. The ring retains unfinished device copies after cancellation.

In managed runs launched by Caliper App (`CALIPER_RUN_DIR` set), `caliper.watch()` registers the `caliper.checkpoint` and `caliper.stop` actions automatically. Invoking `caliper.stop` flushes pending frames, closes the stream server cleanly, and raises `SystemExit(0)` at the next checkpoint before weights change.

## Live Interventions

Watched models expose live intervention points through `caliper._ablate.points(model)` and `InterventionExecutor`. Every leaf and composite module registers under its dotted name, such as `fc1`. Bounded convolutional layers also expose per-channel points (`conv1#3` up to 256 channels), and multi-head attention layers expose per-head points (`blocks.0.attn#2`). `HookedTransformer` models also expose semantic probe points (`layers.0.resid_pre`, `layers.0.attn_out`, `layers.0.mlp_out`, and `layers.0.mlp_in`).

Viewers and agents submit structured `intervene` controls supporting five operations: `ablate`, `add`, `scale`, `clamp`, and `patch`. Each intervention can include optional `from_step` and `until_step` bounds. At each step boundary, `Controls` activates due interventions, installs their PyTorch forward hooks, and retires expired interventions cleanly. `caliper._ablate.suspend(model)` and `caliper._ablate.rows(model, indices)` let code compare clean and intervened rows inside one forward pass without removing hooks.

## Permission Rules

Control permissions follow explicit opt-in rules enforced by the transport layer:

| Route | Default Control Policy | How to Change |
|---|---|---|
| Local shared-memory session | No control channel (view-only) | Use `caliper.serve()` or `caliper.connect()` |
| Direct `caliper.serve()` | Allowed for any local client with session token | Pass `caliper.serve(control=False)` for read-only |
| `caliper serve` hub | Denied (`forbidden`) for all viewers | Start hub with `caliper serve --allow-control` |
| Caliper App `--api` hub | Denied (`forbidden`) for all viewers | Start the app with `--api --allow-control` |

Every stream connection requires a loopback host and a valid session token. When control is disabled, viewers still inspect the run state, parameter values, actions, and interventions in read-only mode, and any mutation request receives `forbidden`. Linked selection (`caliper.items`) is observational rather than mutating, so viewers can select items regardless of `--allow-control`. Wire details appear in [Run Control Messages](../reference/run-control-messages.md), and Caliper Py call details appear in [Run Control Calls](run-control-calls.md).
