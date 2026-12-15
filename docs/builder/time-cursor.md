# Time Cursor

The time cursor moves over the recent steps that Caliper keeps. Every panel that reads kept steps shows the value at the cursor. The cursor changes only the view, and the run goes on.

## Step History

Caliper App keeps the recent values of a source in its own memory. The script keeps nothing for it. The key `history` of a source sets how many steps the app keeps.

While a run is attached, Caliper also retains snapshots of live views that no instrument uses yet.
Each view retains up to 64 steps by default, within the same memory budget as source history.
An evaluation view (`live:eval.*`) retains only its newest snapshot.
An active source can request more steps through `history`.
When an instrument opens, its source receives the retained snapshots with its transforms and depth limit.
An evaluation source (`live:eval.*`) with no `history` or `history = 0` keeps no steps and always shows its newest reply.
Each saved instrument recovers the rings of its evaluation sources with positive `history` after another instrument opens.
Other sources rebuild from raw snapshots and include the steps kept while the instrument was closed.
This keeps evaluations with different batch shapes separate without making training history stale.
An ended run retains this history until detachment or a workspace change.

The Stable Diffusion capture retains source snapshots and GPU resources for all 51 evaluations.
Model 3D and Word Attribution can select each evaluation after the capture ends.
Fine-Tune retains samples at its configured interval and selects the nearest sample for each run.

```toml
[[source]]
id = "act"
catalog = "live:blocks.0.attn.proj.act"
history = 2048
transform = [
  { op = "slice", axis = 0, start = 0, stop = 64 },
  { op = "reduce", fn = "norm", axis = 1 },
]
```

The app keeps the value after the longest run of steps from the start that read no reference. A source without references thus keeps its final value. It keeps one value for each step, and a later value of a step replaces an earlier one. The step comes from the stamp of the snapshot. The network transport retains stamped snapshots and published resources before the next display frame.
Point history keeps older values when a source changes shape. A window uses only the newest contiguous run with one shape.
Thus arrivals between frames remain available within the history limits.

While the script calls `caliper.step()` in Caliper Py, a live source updates only on the pass steps of the shared cadence, a few times a second on a fast run. The gaps between kept steps are thus as wide as the steps between two passes. A watched series still delivers every value. See [Views in the Cadence](../agents/gpu-programs.md#views-in-the-cadence).

| Rule | Value |
|---|---|
| Depth | `history` is from 0 to 65,536 steps. A source whose root is a live tensor and that has no `from` keeps 64 steps by default. Other sources keep none by default. |
| Budget | All retained runs share 2 percent of physical RAM with a 768 MiB floor (`CALIPER_HISTORY_BUDGET` overrides it). Published resource versions use at most 512 MiB of that budget with at most 128 resources per run. Sources share at least the other 256 MiB, and one source keeps at most 128 MiB. Memory-pressure warnings from the OS also shrink kept rings. [Resources and Step History](../agents/pieces.md#resources-and-step-history) gives resource limits. |
| Reset | A managed run has separate history. A new blueprint or changed chain reads retained live snapshots to fill its source history. |

When a finished demo instrument reopens, Caliper restores its run history and published resources.
Inactive instrument rings share the same source budget, and the oldest rings leave first when the data exceeds it.
Inactive runs share the same total budget and resource limit with the active run.
When that data exceeds either limit, Caliper evicts the oldest inactive run.
Caliper retains at most 16 inactive runs and releases them when the system reports memory pressure.

When the requested steps need more than the budget, the app shortens the largest rings first. `cursor.get` gives the depth that each source keeps. A source that keeps fewer steps than requested has a `note` that names the source and the limits and suggests a reduce step before the kept value. `history` on a source whose root is not a live tensor is `blueprint.history_not_allowed`, and a value outside the range is `blueprint.out_of_range`.

Over `caliper.serve()`, each value of a live series carries the step at which the script logged it. A source over a live series that states `history` keeps each value at its own step. For an unstamped series, that source keeps the newest value at the arrival step. A window over that source then gives the values with their steps. A series without `history` keeps nothing in step history, and the series panel draws its ring as before.

## Series History

A chart over a stamped series shows the recorded scalar values from step 0 (the first step of the run). This holds when its instrument opens at the start of the run, during training, or after the run ends. The live view of a series holds its newest 65,536 values with their steps, and `history` is at most 65,536 steps. In each frame, Caliper gives each source over the series every value of the run that the view holds, at its step. A source that opens late thus receives the full series from step 0, and new values follow. The same applies when a source grows its `history` or when memory pressure ends.

When the script corrects an earlier value, the kept step changes with it. Steps that left the view stay in the source up to its depth. `StepHistory::series_events()` keeps each appended value in order under one lock when it decides whether a run restarted on the same link. When an appended value arrives at an earlier step, it starts a new epoch, drops prior steps after that step, and keeps the new value. Steps up to the restart step stay, and Caliper trims each ring to its depth after the last appended value.

The chart shows fewer steps in three cases. In each case the catalog entry of the series (`catalog.describe`) has a warning that gives the cause:

- The first values of the run left the view before Caliper read them. This occurs when Caliper attaches after the sender dropped them, or after more than 65,536 values. The history then begins at the oldest value that the view holds.
- The history budget gives the source fewer steps than the series has. The source keeps the newest steps.
- The system reports memory pressure. The source keeps the values that arrive, and Caliper restores the other steps when the pressure ends.

An unstamped series has no recorded steps. Caliper keeps its newest value at the step of the run at each arrival, and its catalog entry says so. An instrument that the workspace does not hold, opened after the run detaches, reads the newest steps that Caliper kept for the series. That is 64 steps, or the largest `history` that an instrument of the workspace states for the series.

## Window Step

The step `window` stacks the kept steps of another source. It is the first step of a source and reads the kept steps of the source that `from` names. That source must keep all of its steps, or the validator gives `blueprint.no_history`.

| Key | Type | Meaning |
|---|---|---|
| `start`, `stop` | Integer step numbers or references | The first and the last step, both included |
| `steps` | Integer from 1 to 65,536, or a reference | The last N kept steps up to the cursor |

`steps` excludes `start` and `stop`, and a window with both is `blueprint.bad_transform`. Without a key, the window holds every kept step. A window never holds a step after the cursor. A window over a tensor source gives a tensor with shape (W, ...) in step order. A window binds as the columns `step` and `value`, such as `x = "loss_window.step"`.

## Cursor

The cursor is the built-in state `cursor`. A reference reads its fields. Only the transport, the cursor commands and new steps change them.

| Field | Type | Meaning |
|---|---|---|
| `step` | Integer | The step that the panels show |
| `first` | Integer | The first step that the cursor can hold |
| `latest` | Integer | The newest step that the app received |
| `live` | Boolean | Whether the cursor follows the newest step |
| `playing` | Boolean | Whether the cursor moves toward the newest step |
| `speed` | Number | The steps for each second of play, from 0.1 to 1,000 |

The cursor is live when a blueprint opens, and it moves to each new step. During playback it moves through the available range. It becomes live at the newest step. A held cursor stays at its step. Step back and step forward move between available steps. A request outside the range goes to the nearest available step. The result gives the applied step.

The range starts at the first cursor step that the retained bindings in each panel with a fixed required window can serve. The window needs a retained sample at or before that step. A direct binding without a retained sample can use a live value without a step stamp. The current source choices and window bounds apply to the range. Static inputs and on-demand replies use their own availability rules.

Only fixed window bounds set the start. When all windows use cursor-dependent bounds or the panels use no windows, the cursor uses the union of kept steps.

## Latest at the Cursor

Each panel shows, for each timed source, the newest kept value at or before the cursor. A source with `from` evaluates its own steps on that value. If the source has no kept value at the cursor, Caliper checks the raw snapshots of the run. A live value without a step stamp can serve any step. If a timed source has its first publication after the cursor, the panel reports that source as unavailable.

An evaluation source (`live:eval.*`) with no `history` or `history = 0` keeps no steps and shows its newest reply at any cursor step. It contributes no step to the source gate and sets `live_only` in its data at a held cursor. While a new live evaluation runs, a panel holds its previous complete frame without blanking, as in Stroke Evidence. In `python/caliper/_watch_eval.py`, cached `run.eval` replies preserve the step at which the model evaluated the input. Thus a later subscriber or a held cursor receives the true evaluated step rather than a later live step. A UI piece can request a new evaluation when its result is absent at that step.

Caliper Web sends its local cursor step with `panel.data`. Caliper App resolves sources and resources at that step. The app cursor stays in place.

| Panel | At the cursor |
|---|---|
| `series` | The points up to the cursor, and a vertical line at the cursor when it is not live |
| `heatmap`, `image`, `histogram`, `points`, `table` | The value of each source at the cursor |
| `text` and readouts | Each field at the cursor |
| `scene` | Each entity at the cursor. A live scene from the script stays live, and the info line says so. |

`panel.data` states the step that a panel shows in `data.cursor`, with the keys `step`, `live_only` and `window`. A panel that reads one value has the step. A panel that reads a window has the window and no step.

## Transport Control

The control kind `transport` binds `cursor`. It shows, from left to right, a step back, Play or Hold, a step forward, Live, a speed menu and the step as text. The speed menu shows only when the cursor is placed, in a hold or in a replay. While the view follows the live run, the control reserves its place and draws no menu. The text reads "Live" or "Held" beside the step number. The option `speed` sets the speed at open, with a default of 10. With `keys = true`, the default, Space plays or holds, the arrow keys step, Home goes to the first kept step and End goes live.

## Run Pause and Cursor

The pause of the run and the cursor are two things. A pause stops the script at a step boundary. The cursor chooses which kept step the panels show. A hold never pauses the run, and a pause never moves the cursor. The run has its own button, a control bound to `run:pause`. While the run is paused, the transport shows the chip "Run Paused".

## Cursor Events

The event kind `cursor` has the keys `change`, `step`, `first`, `latest`, `playing` and `speed`. The change is `live`, `held`, `playing`, `moved` or `clamped`. A move by a command, a step or a key adds `moved`. A move by play or by a new live step adds no event, so that the ring of 1,024 events keeps room for decisions. [Scene and State Tools](../agents/scene-and-state-tools.md#cursor-commands) lists the commands.
