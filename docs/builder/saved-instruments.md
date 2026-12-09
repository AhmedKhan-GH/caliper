---
kind: procedure
---

# Saved Instruments

A saved instrument is a blueprint-based instrument that you keep in a workspace and change. This page shows how to copy a bundled instrument, change the copy, undo the changes, and get them back after a restart. [Workspace](workspace.md#saved-instruments) gives the reference for each action.

## Copy of an Original

A bundled demo instrument, such as Class Separation in the MNIST demo, is an original. A save cannot write over an original, thus you change a copy of it.

1. Open the demo from Projects on the landing screen, then choose **Home** to view its instruments.
2. Select the instrument row, then choose **Actions** and **Open as Copy** in the Inspector.
3. Accept the suggested name, such as Class Separation Copy, or type a new name and ID.
4. Confirm the dialog.

The copy opens in the same workspace and keeps the pieces of the original. A later update of the demo does not change the copy, because the copy pins the piece versions that it uses.

## Changes and Undo

Press ⌘B to show the builder pane, and then change the copy. Each gesture is one undo step. The status bar shows `unsaved` until you save. [Builder Pane](builder-pane.md) describes the regions of the pane and their keys.

An agent can change the same blueprint through Caliper MCP or the side chat. All the edits of one agent turn make one undo step, thus one **Undo** removes the whole turn. The side chat ends a turn when the agent ends it. Caliper MCP uses the turn ID that the client sends. [Caliper API](../agents/http-api.md#post-v0commandsname) describes the rules for steps.

## Save, Rename and Remove

Choose **Save** in Build mode to write the copy to the `instruments/` folder of the workspace. On the landing screen, select the row, then choose **Actions** and **Rename** to give the copy a new ID. Choose **Actions** and **Remove** to delete the copy after confirmation. **Undo** restores a removed copy or its previous ID.

## Restart Recovery

The workspace keeps the open blueprint and its undo history on disk. A quit without a save keeps every step, and after a crash the app uses the last complete checkpoint. When you start Caliper App again, it opens the last demo workspace that you used.

1. Select the row that shows the **unsaved** mark.
2. Choose **Open**. The page opens the working copy with your edits.
3. Press **Undo** and **Redo** in Build mode to move through the restored steps.

[Session Recovery](workspace.md#session-recovery) describes what the app restores and what it does after a crash.

## Instrument Processes

On macOS, a native library instrument, such as the C++ MNIST instrument, runs in its own host process. A crash stops only that host process, and a hang leaves the app responsive with a **Stop** action. After a fault, the app shows a fault card with a **Restart** action and keeps your workspace open. Blueprint-based instruments run in the app process, because the app validates each blueprint before it draws it. [Trust Model](../instruments/trust-model.md) describes the process model.

## Demo Script

`tests/acceptance/m17_demo.py` runs all the steps of this page without a person, in the hidden app, on the real MNIST demo. It copies Class Separation, applies one hand edit and one agent turn of three edits, and checks two undo steps. Then it stops the app with `SIGTERM`, starts it again, and checks the unsaved copy and both steps. It moves undo and redo to both ends, then saves, renames, and removes the copy. Last, it opens the C++ MNIST instrument, ends its host process, and checks that the app still answers a command. CTest runs it as `caliper_m17_demo_acceptance`.
