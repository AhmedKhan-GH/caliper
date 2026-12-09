# Managed Runs

An agent that uses Caliper MCP (`caliper-mcp`) can start a Python script in the workspace, watch it, and stop it. The Training Debugger adds run forks. Until then, `run.fork` refuses. It needs no terminal and no helper script. The model runner of Caliper App starts each script as a child process, called a managed run. Five tools give the agent this control. [Run Control and Events](run-control-and-events.md) describes the tools that act on a run.

## Runs Panel

The Runs panel is hidden in the beta. It has no button and no shortcut, and nothing in the app opens it. Caliper App starts the run of the built-in demo by itself when you launch the unchanged demo. A run that an agent starts with `run.start` shows its card in the approval tray. Use `run.list` to list the runs.

## Tools

Each command maps to one Caliper MCP tool with the first dot of its name replaced by `_`, such as `run_start`. The commands run on the frame thread of the app. A command never waits for a child process. Thus `run.start` answers at once with the state `starting`, and the runner finishes startup in the background.

| Command | Arguments | Function |
|---|---|---|
| `run.list` | None | Lists the managed runs and the script that you attached yourself |
| `run.start` | `script`, `args`, `params`, `id` | Starts a script of the workspace as a managed run |
| `run.fork` | `run`, `params`, `id` | The Training Debugger adds run forks. Until then, `run.fork` refuses |
| `run.stop` | `run`, `kill_after_s` | Stops a run at its next checkpoint, and ends its process after a limit |
| `run.logs` | `run`, `lines` | Returns the last lines of the output of a run |

The `script` is a path in the workspace, relative or absolute. The command fails with `run.script_refused` when the real path of the file is outside the workspace. The `params` argument is a list of at most 64 pairs of `name` and `value`, because every schema of the command table is closed. Without `id`, the runner makes the id from the file name of the script and a number, such as `train-1`. An id must match `[a-z0-9-]{1,40}`.

## Start and State

A managed run can enter the `starting`, `running`, `paused`, `finished`, `exited`, and `failed` states. The runner sends a `run` event of change `runner` each time a run changes state. The agent waits for that event with `events.wait`, or it reads `run.list`. A run enters `running` after its script writes its stream link and the runner connects. A run that ends with exit code 0, or after a stop, enters `exited`. A run that ends with another code, or writes no link file within 120 seconds, enters `failed`.

Each entry of `run.list` has `id`, `managed`, `state`, `script`, `args`, `params`, `parent`, `step`, `exit_code`, `attached`, `stopping` and `error`. The script that you attached yourself, with `--url` or from the landing screen, shows with the id `user` and `managed` false.

## Finished Runs

A hosted script with an active model watch enters `finished` after its last step. The process keeps the final weights and answers `run.eval`. The run also keeps `kept/checkpoint-<step>.pt` after the last update. The Training Debugger adds run forks from this checkpoint, and `run.fork` refuses until then. Open any project instrument or scrub its retained steps. To train again from the start, use `run.start` with the same script and a new run ID. The finished process exits when you stop it or close the app. A viewer without the `finished_runs` capability sees the compatible `paused` state.

If a script removes its watch or calls `caliper.close()`, call `caliper.finish()` first, after successful training. This call returns immediately outside a managed run. The Examples feature check also requires this call. Install the Examples feature again after an app update if an older managed runtime lacks it.

## Fork

The Training Debugger adds run forks. Until then, `run.fork` refuses with `run.fork_unavailable`, shows no approval card, and starts no run.

When the Training Debugger arrives, `run.fork` will take a managed run in the `running`, `paused`, or `finished` state. The runner will ask the parent for a checkpoint. Then it will start the same script with the same arguments from that file and apply the new `params`. The fork will keep the model and optimizer state of the parent and record the parent id in `parent`. Every parameter that the fork does not name will keep the value from the parent. If the checkpoint fails, the fork will enter the `failed` state with the message of the action.

## Stop

`run.stop` asks the script to end at its next checkpoint, and the script ends with the exit code 0. When the process is still alive after `kill_after_s` seconds, the runner asks it to end by its process id. After 2 more seconds, the runner ends it by force. The default limit is 10 seconds. A run without a connection yet ends at once. No process outlives the app, because the runner ends every child by its process id when the app closes.

## Review Cards

A managed run executes Python code on your computer. As a result, `run.start` waits for your card in the approval tray in the modes Ask and Accept edits. No rule of a session and no saved rule removes this card. The mode Allow all runs it without a card. The mode Read only refuses it. The Training Debugger adds run forks. Until then, `run.fork` refuses with `run.fork_unavailable` and shows no card. The card shows the script, the arguments, the parameters, and the Python interpreter path and source. Caliper checks the selection and the executable’s file metadata at approval and immediately before launch. If either check detects a change or cannot verify the file, the run needs a new review. Caliper then passes the reviewed path to the operating system. `run.stop` is a `run` command as in [Run Control and Events](run-control-and-events.md#approval-rules): it asks the origins `agent` and `mcp`, and a rule can allow it.

## Logs and Files

The runner writes the standard output and the standard error of each run into `output.log` of its folder, `runs/<id>/` in the workspace. The same folder holds the link file and the checkpoint files. `run.logs` returns the last lines of the log, from at most the last 256 KiB of the file. The default is 50 lines, and the most is 200.

## Two Runs in One Panel

The app attaches to one run at a time. It attaches to a new run when that run becomes ready. The commands `run.state`, `run.set_param`, `run.action` and `run.pause` take an optional `run` argument. When it names a run that the app does not show, the app switches its attachment to that run at the next frame.

A panel can draw data from a run that the app does not show. The catalog source `run:<id>/<view>` names a series, heatmap, or image view of the managed run `<id>`, such as `run:train-1/loss` or `run:train-1/sample`. The runner reads each view through its own connection and keeps data until the app closes. Each series keeps at most 262,144 values, and each heatmap or image view keeps its latest snapshot. A panel draws these sources as it draws `live:<view>`.

When a heatmap or image view sends step stamps with one shape, the runner keeps up to 64 snapshots per view within 64 MiB. The catalog lists the kept step numbers as `run:<id>/<view>/steps` and the stacked snapshots as `run:<id>/<view>/history`. When the Training Debugger adds run forks, a fork series will start at its checkpoint step, while `live:loss` counts from 0. Until then, `run.fork` refuses, and one panel with `run:train-1/loss` and `run:train-2/loss` shows two managed runs on one step axis. `catalog.list` with the kind `run` lists all of these sources.

## Errors

| Code | Cause |
|---|---|
| `command.not_available` | The session has no model runner |
| `history.conflict` | Caliper detects a change to the reviewed Python interpreter or cannot verify the review data |
| `run.script_refused` | The script is outside the workspace, or it is not a file |
| `run.bad_id` | The id does not match `[a-z0-9-]{1,40}` |
| `run.exists` | A run of this id exists in the workspace |
| `run.fork_unavailable` | The Training Debugger adds run forks. Until then, `run.fork` refuses |
| `run.not_found` | No run of this id |
| `run.not_ready` | The run has no connection yet, or it ended |
| `run.not_managed` | The command needs a managed run, and `user` is your own script |
| `run.start_failed` | The interpreter or the process could not start |
