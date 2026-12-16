# GPU Programs

An agent that uses Caliper MCP (`caliper-mcp`) can write a WGSL program that runs on the GPU over a live tensor of a training script. The program draws new geometry in a scene panel or new pixels in an image panel. The script runs a program in its own process on the tensor in place, and the program never writes the tensor. A program runs only in a build of Caliper App that includes the WGSL compiler library, enabled from source with `CALIPER_WGSL_FROM_SOURCE=ON`. [Run Control and Events](run-control-and-events.md) describes the intervention tools and toggle control that pair with this feature.

## Tools

Each command maps to one Caliper MCP tool with the first dot of its name replaced by `_`, such as `program_create`. The first three commands edit the open blueprint and produce a diff, one undo step, and a journal entry, as panel commands do.

| Command | Arguments | Function |
|---|---|---|
| `program.create` | The keys of a program declaration, `dry_run` | Adds a program to the open blueprint |
| `program.patch` | `id`, a merge patch, `dry_run` | Changes a program and checks it again |
| `program.remove` | `id` | Removes a program |
| `program.status` | `id` | Returns the state of each program |

The app sends each program of the open blueprint to the script that it is attached to. It sends them again after each new attachment. Without an attached script, the state of a program is `waiting`. The person's own agent needs no review card for a program, because the sandbox is always on and the panel shows the source. The review settings of the other blueprint edits apply to these edits.

## Linux CUDA Inputs

The [Linux wheel](../development/setup-and-build.md#linux-training-build) includes `caliper._producer`, which runs WGSL compute passes on Vulkan. The CUDA and Vulkan devices must have the same UUID. All tensor inputs of one pass must use one CUDA device.

Caliper can import a contiguous tensor from its registered host memory or its Vulkan memory pool. The producer retains the allocation and reads the tensor in place. The default PyTorch CUDA allocator does not supply either type of storage. The producer returns `program.import_refused` for an unsupported allocation. If the Vulkan device fails, allocate new pool tensors on the replacement device.

A remote install can stay in `waiting` until the next model step or paused pass. The model thread owns the CUDA allocations and creates the runtime. Before a pass, the producer waits for the CUDA writes to finish.

## Programs

A program has one compute pass with one dispatch. Its declaration holds the WGSL source, its inputs, one output and its limits.

| Key | Meaning |
|---|---|
| `id` | The id of the program, at most 55 characters |
| `wgsl` | The WGSL source, at most 64 KiB |
| `entry` | The compute entry point. It is the one compute entry point when absent, and it is never named `main`. |
| `inputs` | At most 8 pairs of `var` and `source`, where `source` is a live tensor `live:<name>` |
| `output` | One output of kind `geometry`, `pixels` or `tensor` |
| `workgroups` | Dispatch counts `[x, y, z]` for the compute pass |
| `limits` | `time_ms`, `memory_mb` and `every`, each optional |

An input names a tensor of the script. The name is a parameter name of `model.named_parameters()`, such as `0.weight`. A parameter name with `.grad` added is its gradient, and a module name with `.act` added is the last output of the module. Script tensors published with `caliper._publish` also bind through `live:<name>`. Script-only tensors stay inside the script process and do not appear in `catalog_list` or `catalog_describe` until a `tensor` or `pixels` program publishes `live:program.<id>`. The program declares each input at `@group(0)` in order as `var<storage, read>`, and missing inputs keep the state `waiting`.

A geometry output draws as one entity of a scene panel. It has the keys `panel`, `entity` (`programs/<id>` when absent), `part` (`points` or `lines`), `max_count` (at most 1,000,000), `arrays` and an optional `style` with `colormap`, `vmin` and `vmax`. The program declares each array of `arrays` as `var<storage, read_write>`, and also a counter `count: atomic<u32>`. The runtime sets the counter to zero before each pass, and the first `count` items of each array are valid after it. The array `positions` is necessary, with three floats for each item. The arrays `colors` (one packed RGBA8 value for each item), `values` (one float for each item) and `radii` (points only) are optional.

A pixels output has the keys `width` and `height` (each at most 2048) and `format` (`rgba8unorm`). The program declares `pixels: array<u32>` with one packed RGBA8 value for each pixel in row order. The script publishes the image as the live view `program.<id>`, and an image panel shows it through a source whose catalog id is `live:program.<id>`. Because of this name, a program id has at most 55 characters.

A tensor output has `kind = "tensor"` and `shape` (1 to 4 dimensions). After its input bindings at `@group(0)`, the program declares `out: array<f32>` as `var<storage, read_write>` in row-major order. The script publishes that tensor into the app catalog as `live:program.<id>`. A blueprint `[[source]]` with `catalog = "live:program.<id>"` can keep `history` in `StepHistory` and run `[[source.transform]]` steps (`normalise`, `window`, `slice`). That source then feeds declarative panels or `sources.tensor(slot)` inside `ui.luau` ([Pieces](pieces.md#ui-pieces-and-live-interaction)).

A program can also declare one uniform buffer with the name `caliper`. The runtime fills it before each pass with the step, the count of earlier passes, the sizes of the output, the seconds since the install, and the cadence of the pass.

| Limit | Default | Maximum |
|---|---|---|
| `time_ms`, the wish for the GPU time of one pass | None | 50 |
| `memory_mb`, the output buffers and the bound tensors | 64 | 512 |
| `every`, the fewest steps between two passes | 1 | 10000 |

## Sandbox Rules

The sandbox is always on. The same checks run in the editor before an edit, and in the script before a program runs. A failed program is an error of its panel and never of the training script or the app. The checks run in this order, and the first failure stops the program with its code:

1. The ids, the counts, the sizes and the limits are inside their maximums.
2. The source is inside its size limit and has no `enable`, `requires` or `diagnostic` directive.
3. The compiler parses and validates the source. It refuses a store to a `var<storage, read>` binding.
4. A program has its compute entry point, with at most 256 invocations in a workgroup.
5. Each binding is declared, each input is a read-only storage buffer, and each output has its kind and its access.
6. The script imports each input in place on its device and never copies a training tensor. The import is read-only.
7. The output buffers and the bound tensors are inside `memory_mb`.
8. The frame validation of the graphics layer checks the bind groups and the dispatch.

A program has no file access, no network access and no access to a tensor that it does not declare. The runtime measures the GPU time of each pass. A pass over `time_ms` does not stop a program. A browser does the same with a page whose frame work is long: `requestAnimationFrame` calls the page at a lower rate, and the browser does not stop the page. A stated `time_ms` is the wish of the program for its GPU time in each pass interval of the cadence. When the median of the last three passes is above `time_ms`, the program runs in one pass interval of `ceil(median / time_ms)`. A median of three is the smallest odd median that one slow pass, such as a cold first pass, cannot move, thus the program has its first three passes before its rate can change. For example, with a cadence N of 4 steps, a `time_ms` of 4 and a median pass of 9 ms, the program runs in one pass interval of 3, that is every 12 steps. Its average GPU time in each pass interval is then 3 ms. It continues to run with the warning `program.slow_pass` when that rate is below the rate that its `every` and the cadence give it, and its rate comes back when its passes are faster. A program without `time_ms` has no wish of its own and follows the cadence alone. Caliper waits for each pass until the GPU ends it, with no clock of its own. Thus a long pass holds its training step. A hung device stalls the training's own GPU work in the same way, because PyTorch blocks on that work too. A producer that does not block the training thread is a post-beta follow-up. When the driver ends the command buffer of a pass with an error, such as a GPU fault, the pass does not count as a run, and its outputs keep the last run. The status gets the error `program.pass_failed` with the text of the driver (the error domain and code, and the state of each encoder), and the program runs again at its next pass. When the error says that the process lost the device (Metal's access revoked or device removed), every program stops on that runtime. The library then makes a new runtime and compiles the programs again at their next pass, and until then each one waits with the error `program.device_lost` and the change `failed`. When no new runtime can be made, every program stops with `program.device_lost`.

## Errors

Each error has a code and one plain sentence. A message that comes from the compiler also has a line and a column in the source that the agent sent.

| Code | Cause |
|---|---|
| `program.exists`, `program.not_found` | The id is already there, or is not there |
| `program.bad_target` | The panel is not a scene panel, or the blueprint has no such panel |
| `program.too_large`, `program.over_limits` | A size, a count or a limit is above its maximum |
| `program.directive_not_allowed` | The source has a directive |
| `program.compile_failed` | The compiler refused the source, or the entry point is named `main` |
| `program.no_entry` | The source has no compute entry point, or not the named one |
| `program.binding_undeclared`, `program.output_mismatch` | A binding is not declared, or an output has the wrong kind or access |
| `program.writes_input` | An input is not `var<storage, read>` |
| `program.compiler_unavailable` | The build has no WGSL compiler library |

Without the compiler library, `program.create` applies the edit with the warning `program.not_checked`, and no program runs. A host reports these codes in the status item and in a `program` event: `program.unknown_input`, `program.import_refused`, `program.over_memory`, `program.layer_refused`, `program.over_budget`, `program.slow_pass`, `program.pass_failed`, `program.device_lost` and `program.unavailable`.

## Program Status

`program.status` returns `programs`, and each item has the same keys. The key `host` is `script` for a program, `viewer` for the draw half of a piece, and `none` for an item that no host runs.

| Key | Value |
|---|---|
| `id`, `kind`, `host`, `state` | The id, the kind (`geometry`, `pixels`, `tensor`, `operator` or `piece`), the `host` role and the state (`waiting`, `review`, `compiled`, `running`, `refused` or `stopped`) |
| `every`, `every_min` | The steps between two passes of the program, which is the shared cadence N or a multiple of N for a larger declared `every` or for a lower rate after slow passes, and the `every` of the declaration |
| `last_pass_ms`, `last_cost_ms`, `step_ms` | The GPU time of the last pass, the pass cost `D` (in training runs, the overhead added to the wall clock, and in interpretability runs, the program work time), and the base training step time `b` (null in interpretability runs) |
| `median_pass_ms` | The median GPU time of the last three passes, which a stated `time_ms` compares to set the rate of the program, or null |
| `overhead_share`, `passes_per_s` | The measured share `D / (N * b)` of training time (null in interpretability runs or before measurement), and the passes a second over the last 8 passes |
| `last_step`, `runs` | The step of the last pass, and the count of passes |
| `memory_bytes`, `memory_limit_bytes` | The memory in use and its budget |
| `error`, `warning`, `sha256` | The last error and any active warning as `code`, `message`, `line` and `column`, and the SHA-256 of the source that the runtime executes |

A program from a [foreign blueprint](pieces.md#foreign-blueprints) stays in `review` until `provenance.reviewed` contains its source hash. For a piece, the person selects **Approve piece** in Caliper App to record that hash. Agents cannot approve a piece through `provenance.approve`.

## Program Events

The tool `events_wait` takes the kind `program`. The keys of the event are `program` (the id of the status item), `change`, `host`, `code`, `message`, `line` and `column`, and the common key `panel` holds the target panel. The change `compiled` means that a host compiled the program. The change `warned` means that a program went over a budget such as `program.over_budget`, `program.slow_pass` or `program.draw_over_time` while it keeps running. The change `failed` means that the GPU ended a pass of the program with an error. The program continues to run, and its status has the error `program.pass_failed` until its next good pass. The change `refused` means that a check refused it, and the change `stopped` means that the memory budget or a lost device stopped it. An agent waits for the event instead of a fixed time.

## Cadence

A program in a training run does not run on each step. It runs every N steps, and the script sets N by feedback from the time that the passes add to the wall clock. The aim is that the passes take at most 4 % of the training time. The rest of a 5 % loss stays for the hooks of `caliper.watch(model, optimizer)` and the publish path.

On Metal, while a program is installed, the script records a `torch.mps.Event` at each step. The record gives the queued work of torch to the GPU without a wait. The script reads with `query()` which marks completed, and it takes the completion times from these reads. A step without a pass never waits.

From the completion times, it measures two times for each cycle between two passes. The base step time `b` is the median of the last 9 cycles. The overhead `D` is the mean of the last 8 cycles without the largest and the smallest. It is the time that a pass adds to the wall clock. Control pauses, actions, and interpretation requests inside `caliper.step()` reset the open cycle and do not count as program overhead.

Then N follows from this rule:

```text
N_want = ceil(D / (0.04 * b))
N_max  = max(3, min(10000, ceil(10 s / b)))
target = min(max(N_want, 3), N_max)
```

N moves up by at most a factor of 2 for each update. It moves down by at most a factor of 1.5, and only when it is more than 25 % above the target. N is at least 3, and it is 3 before the first measured pass. A new program runs at the first step boundary after its inputs and compiled program are ready. Later passes follow the measured cadence.

A paused checkpoint runs the programs of the open instrument once at that step. A new instrument can install programs during the pause. A viewer that subscribes to a tensor or pixel output receives the result from the paused step. Training resumes at its usual cadence.

At a pause, the producer runs each ready program once, including programs that a new instrument installs. Each snapshot carries the step number of that pause. A later pause gets fresh results even if the script uses the same step number again.

A viewer that subscribes during a pause receives the current tensor or pixel output. If the resource queue is full, the producer keeps the output in the program buffer and retries when space is available.

All programs share the pass steps, and one pass runs every due program. A declared `every` asks for a slower cadence and never for a faster one. When `N_want` stays above `N_max` for 3 updates in a row, and the smallest declared `every` is below `N_want` too, programs other than built-in library pieces get a recoverable `program.over_budget` warning and keep running. Built-in library pieces get no hard stop and no `program.over_budget` warning. A loop that already waits for the GPU at each step, for example with `loss.item()`, gets a mark only every 8 steps, before a pass and at the pass.

The draw half of a piece in a viewer follows the same rule. A built-in library piece gets no time-based stop of its draw, and a late frame of it draws late. A workspace or inline piece gets the recoverable warning `program.draw_over_time` first. Only a frame of its draw that is not done after 30 s stops it with `program.draw_timeout`. A late frame that the driver ended stops every piece with `program.draw_timeout`. [Draw Budget and Removal](pieces.md#draw-budget-and-removal) gives the rules of the draw half.

The training-overhead cadence and `program.over_budget` do not apply to interpretability runs, where a step is not a training step. In an interpretability run, `step_ms` and `overhead_share` stay null, `last_cost_ms` measures only program work, and passes run without training-budget throttling.

`program.status` shows N as `every`, `D` as `last_cost_ms`, `b` as `step_ms`, the share of the training time as `overhead_share` and the rate of passes as `passes_per_s`.

With one geometry program under `caliper.watch(model, optimizer)`, a small model with steps of about 0.4 ms kept 95.9 % of its speed in a quiet run. A medium model with steps of about 11 ms kept 96.8 %. Loops that read the loss at each step kept 97.4 % and 98.7 %.

On the small model, the marks themselves cost about 1 % to 3 % of its short steps, thus its loss is larger than the measured share. On a loaded machine, the small model kept 93.6 % to 94.4 %. Each number is the median of five runs on one Apple machine with torch on MPS. Thus a model with steps below 1 ms can keep less than 95 % of its speed when the machine is busy.

## Views in the Cadence

The cadence of the programs also gates what viewers ask of the run. While the script calls `caliper.step()` and a viewer subscribes, snapshots, series chunks and scene colors run only on the pass steps. As a result, an attached instrument updates its panels a few times a second on a fast run. In the measurement, the panels updated 2.3 times a second when each step slept 10 ms, and 4.4 times a second at full speed.

Every value of a watched series, for example the loss, still arrives. The script gathers the value of each step on the device and moves the values in one chunk at each pass.

While views are attached, the passes keep to 2 % of the training time. GPU programs alone keep to 4 %. The script measures only its own part of a pass, and the work of the viewer on the same snapshots costs the run about as much again.

When the passes come less often than every 0.5 s, for example beside a costly program, the views can get a pass of their own every 0.5 s. They get it only while their own time in a pass is at most 2 % of 0.5 s, which is 10 ms. The cadence does not count such a pass, and the programs keep to N. A script that calls the views by hand without `caliper.step()` keeps its ticks on the clock, at most 60 a second. A script whose checkpoints stop for a second does the same.

Each snapshot of a pass carries the cadence in the SNAPSHOT key `cadence` for a peer that announced `programs`. The keys are `every`, `passes_per_s`, `step_ms`, `pass_ms`, `share`, `budget`, and `limit`. See [Caliper Net 3.2](../reference/wire-protocol-3-2.md). The live catalog of the app gives a live view that the cadence thinned a warning when `limit` is `budget` or `floor`. The tool `catalog_list` shows it in the `warnings` of the entry. For example:

```text
Updates every 19 steps, about 3.4 times a second, because the views and programs that viewers attach keep to 2 % of the training time, and one pass of them costs 8.13 ms against a step of 22.12 ms.
```

A small model with a full instrument attached through the app, with live panels, kept steps, controls and an operator, kept 95.8 % of its speed on a quiet machine. A medium model under the same instrument kept 99.6 %. Before the budget, the same instrument left the small model 55 % of its speed. Each number is the median of five runs on one Apple machine with torch on MPS.
