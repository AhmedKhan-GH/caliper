---
kind: procedure
---

# Saved Instruments

A saved instrument is a blueprint-based instrument that you keep in a workspace and change. This page shows how to copy a bundled instrument, change the copy, undo the changes, and get them back after a restart. [Workspace](workspace.md#saved-instruments) gives the reference for each action.

## Copy of an Original

A bundled demo instrument, such as Class Separation in the MNIST demo, is an original. A save cannot write over an original, thus you change a copy of it.

1. Open the demo from **Demos** on the landing screen.
2. Right-click the instrument tab in the workspace, then choose **Open as Copy**.
3. Accept the suggested name, such as Class Separation Copy, or type a new name and ID.
4. Confirm the dialog.

The copy opens in the same workspace and keeps the pieces of the original. A later update of the demo does not change the copy, because the copy pins the piece versions that it uses.

## Changes and Undo

Press ⌘B to show the builder pane, and then change the copy. Each gesture is one undo step. The status bar shows `unsaved` until you save. [Builder Pane](builder-pane.md) describes the regions of the pane and their keys.

An agent can change the same blueprint through Caliper MCP or the side chat. All the edits of one agent turn make one undo step, thus one **Undo** removes the whole turn. The side chat ends a turn when the agent ends it. Caliper MCP uses the turn ID that the client sends. [Caliper API](../agents/http-api.md#post-v0commandsname) describes the rules for steps.

## Save, Rename and Remove

Choose **Save** in Build mode to write the copy to the `instruments/` folder of the workspace. Right-click the copy tab in the workspace, then choose **Rename** to give the copy a new ID. Choose **Remove** in the same menu to delete the copy after confirmation. **Undo** restores a removed copy or its previous ID.

## Restart Recovery

The workspace keeps the open blueprint and its undo history on disk. A quit without a save keeps every step, and after a crash the app uses the last complete checkpoint. When Caliper App starts without an explicit workspace, URL, or autolaunch, it reopens the last project or demo workspace. The app shows the instrument that was open, and a demo does not start a run automatically. If no readable last workspace exists, the app shows the landing screen over the default workspace.

1. Check the dot on the instrument tab, which marks recovered edits in the open working copy.
2. Press ⌘B to open Build mode.
3. Press **Undo** and **Redo** to move through the restored steps.

[Session Recovery](workspace.md#session-recovery) describes what the app restores and what it does after a crash.

## Instrument Processes

On macOS, a native library instrument, such as the C++ MNIST instrument, runs in its own host process. A crash stops only that host process, and a hang leaves the app responsive with a **Stop** action. After a fault, the app shows a fault card with a **Restart** action and keeps your workspace open. Blueprint-based instruments run in the app process, because the app validates each blueprint before it draws it. [Trust Model](../instruments/trust-model.md) describes the process model.

## Demo Script

`tests/acceptance/m17_demo.py` uses the UI driver, the command script, Caliper API, and Caliper MCP to check the built-in MNIST demo. The script checks Class Separation by default. The installed app check uses `--instrument` to select Class Separation, Stroke Evidence, and Spatial Robustness in turn. The script launches the demo, then checks that `instrument.save` refuses a write to the read-only original.

Next, the script opens a copy, applies one hand edit, and starts a live MNIST run. It checks live data in the copy and applies three edits with the same MCP turn ID. It stops the app with `SIGTERM` and restarts it without an explicit workspace. Before the first undo, it checks the blueprint page, the selected copy tab, its unsaved dot, and the recovered undo steps. Then it checks the restored titles during undo and redo. After it saves, renames, and removes the copy, it checks the files and occupied IDs.

Last, it launches the C++ MNIST instrument, waits for its first frame, and ends its host process with `SIGKILL`. It verifies the quarantine reason and checks that the app still answers a command, and CTest runs it as `caliper_m17_demo_acceptance`.
