---
kind: concept
---

# Workspace

The workspace is the folder that the builder session works on, and this page describes the session, the blueprint page and the command script.

Caliper App, `caliper dev`, and `caliper shot` hold one builder session for a workspace. The workspace holds loaders, blueprints, saved blueprint-based instruments, the command journal, and the workspace database. The builder commands act on it. [Caliper CLI](../reference/cli.md#workspace) describes the `--workspace` option and `CALIPER_WORKSPACE`, which name the folder.

## Session Lifecycle

The session costs nothing at start-up. The app opens a workspace that `--workspace` or `CALIPER_WORKSPACE` names on a worker thread, once it has drawn its first frame. It creates the folder and its layout when they are missing. The default workspace opens only when something first needs it, such as a command through Caliper API. An app started without either option thus creates nothing there. When the workspace is open, standard error says so with the time it took, and the Activity pane shows a `workspace` line:

```text
[session] workspace /home/me/work/ws (--workspace) opened in 6 ms
```

A workspace that cannot be opened, such as a path that names a file, leaves the app running without the builder. Standard error and the Event Log say why, in a `workspace not opened` line.

Each command that changes the workspace adds a line to the Event Log. The event column shows the command's origin (`ui command`, `agent command`, `mcp command` or `api command`), and the object is the command's name. When the command failed or was denied, the detail is its error code. The command also adds a `[session] command <name> (<origin>)` line to standard error. When the app closes, the session answers the commands still waiting with `command.shutdown` and waits for a running loader to finish. Then it closes the journal and the workspace's database before the process exits.

## Saved Instruments

Open a demo from Demos to use its instruments. Built-in and installed demos use the same actions. When a project opens, its run installs the GPU programs for all its instruments. Each program continues to publish at its cadence while its instrument is hidden.

The saved instruments of a project are the tabs of its workspace ([Project Tabs](#project-tabs)). Right-click a tab for the actions of its instrument. To give a saved instrument a new ID, choose **Rename**. **Remove** asks for confirmation. Undo can restore a removed instrument or its previous ID.

**Open as Copy** asks for a name and opens the copy in the same workspace. **Duplicate** keeps the current instrument open. Both actions suggest the original name followed by Copy. For example, Class Separation Copy gets the workspace ID `class_separation_copy`. You can edit the name and ID before you confirm. The ID must be valid and available.

An original is a bundled instrument, such as a demo's part. An original permits both copy actions, and its tab menu has no **Rename** or **Remove**. The tooltip of its tab says "Original. Make a copy to rename or remove it."

In Build mode, **Save** on an original offers **Save as Copy**. Enter an unused ID to save the current edits and open the copy. Home keeps the draft open. If you replace the modified original or quit the app, the save prompt offers **Save as Copy**.

## Session Recovery

Caliper App opens the last workspace again when it starts. The last workspace is the newest recent project, or the last demo when you opened the demo later. The app shows that workspace at once, on the instrument that was open. A demo does not start a run at that time. A run starts when you choose **Launch** in Demos. The landing screen shows when there is no last workspace. It also shows when the folder of the newest project is missing. That project is then selected in Projects, marked `NOT FOUND`, and the Event Log says that the folder is not there. A workspace that `--workspace` or `CALIPER_WORKSPACE` names, a link that `--url` attaches, and `CALIPER_AUTOLAUNCH` keep the landing screen at start. Each workspace keeps its own document and history.

The tab of an instrument with recovered edits shows a dot. The workspace opens the working copy. A progress bar shows while a panel waits for data or its first frame. If a source is unavailable, its panel shows how to supply the data.

In Build mode, use **Undo** and **Redo** to move through the recovered edits. For an instrument that was never saved, open the project on the landing screen to show it.

If you quit with **Don’t Save**, the instrument file keeps its saved contents. The session keeps your edits for the next time you open the workspace. After a crash, Caliper uses the last complete checkpoint. [Workspace Session Folder](../reference/folders-and-environment.md#workspace-session-folder)

## Project Tabs

The tabs in the top bar are the saved instruments of the project, in the order of the workspace. For a demo, the default instrument comes first. The other parts follow in the order of the demo. Saved copies follow the demo parts. The current instrument has a teal label. A tab shows a dot when its instrument has unsaved changes. When the tabs do not fit, the strip scrolls.

A project opens on the instrument that was open in it. When that instrument is gone, or no instrument was open, the project opens on its first tab. A project with no saved instrument shows the sentence "This project has no instruments." and **New Instrument**.

Click a tab to open its instrument. On macOS, press Command-1 through Command-9 to open one of the first nine tabs from the left. On other platforms, use Ctrl with the same digit. Right-click a tab for **Open as Copy…**, **Duplicate…**, **Rename…**, and **Remove…** ([Saved Instruments](#saved-instruments)). The menu acts on that tab's instrument, and the instrument that shows stays.

Click **+** at the end of the tabs, or press F3, to make a new instrument. **F3 New Instrument** also shows in the page bar. The new instrument opens in build mode. When the open instrument has unsaved changes, the app asks to save them first.

The run continues when you switch tabs. Caliper uses the same workspace and run approval. If the current instrument has unsaved changes, choose **Save**, **Don't Save**, or **Cancel**. For an original instrument, choose **Save as Copy** to keep the changes. Caliper App shows a loading bar while the new view waits for data. Choose **Home** to leave the project.

## Blueprint Page

Use `instrument.list` to see each saved instrument and its origin, read-only status, and unsaved changes. Use `instrument.copy`, `instrument.rename`, or `instrument.remove` to manage the files. To edit a bundled original, copy it and open the copy. [Saved Instrument Commands](../instruments/manifest.md#saved-instrument-commands)

Every successful `instrument.open` shows the blueprint page. It makes no difference whether the command came from the command script, Caliper API, or an agent through Caliper MCP (`caliper-mcp`). An agent's `blueprint.new` or `blueprint.open` shows the page too, so you see the blueprint whose edits you review.

One exception applies when a library instrument's page is showing. An agent never ends your running library instrument, so the blueprint opens in the session and the library instrument's page stays. Activity says `agent opened` with the blueprint's title and how to reach it. The status bar names the blueprint as `instrument <title> open`. Press esc to go Home, then open the project on the landing screen to show it.

In all other cases, the page of the instrument shown before goes, as with Home. The blueprint runtime draws the blueprint in the work area, from the data that the workspace's loaders made. The page bar holds Home and the blueprint's title, where the library instrument page has the instrument's name. The status bar shows the renderer and the device, the workspace's folder name, and the numbers of panels and sources. It adds `unsaved` when the open blueprint changed since it was saved. The jobs tray keeps its place above the status bar. The window's title becomes `Caliper - <title>`, and the Activity pane shows an `open` line.

A click inside a panel focuses it, and its frame turns bronze. Esc first gives up a panel's focus, and then goes back to the landing screen when no panel has focus. Home goes back at once. ⌘B Build in the page bar turns on build mode, the builder pane, where you build and change the blueprint by hand. F3 New Instrument in the page bar, or **+** at the end of the tabs, starts a new blueprint in build mode. Files dropped on the window are imported into the workspace and shown there ([Builder Pane](builder-pane.md)). ⌘O Open in browser in the page bar opens the saved instrument in your default browser. It starts [Caliper API](../agents/http-api.md#app-startup) on loopback when the HTTP interface does not run.

The page reads the open blueprint again after each command that changes the workspace, so a later edit from any origin shows at the next frame. It reads a panel's data again only when the panel changed or a loader ran. A panel over a source that the app serves (a view of the attached live session, a feed channel or a metric) also reads again when its data has a new generation. A new snapshot of the view gives a new generation.

A live session that you attach, from the live page or with `--url`, stays attached while the blueprint page shows. It stays attached after Home and on every other page, so its views keep feeding the blueprint's `live:` sources. Only `⌘D Detach` on the live page, attaching another session or quitting detaches it. The blueprint's live panels then show their offline state. When the session's script ends, its sources keep their last data.

Launching an instrument written as a blueprint opens the same page. You launch it with its tab in the workspace, Enter on its row in Instruments on the landing screen for an instrument from another search folder, `CALIPER_AUTOLAUNCH`, `app.launch` or `POST /v0/instruments/{id}/launch` with its manifest id. The app first validates the blueprint, as `caliper check` does. A blueprint saved in the workspace opens through the session's `instrument.open`. That command comes from the `ui` origin for your own launches. It comes from the caller's origin for `app.launch` and `POST /v0/instruments/{id}/launch`, so an agent's launch over unsaved changes waits on an approval card. The page appears a frame or two after the command runs, and the launch opens the default workspace if it is not open yet. An instrument written as a blueprint found in another search folder is drawn from its file as it is, over the workspace's data, and does not become the open blueprint.

The instrument is `ACTIVE` in the list while its page shows, and `READY` again after Home. The landing screen lists projects in Projects and the installed instruments in Instruments. The blueprint-based instruments of the open workspace are the tabs of its page and do not show on the landing screen.

The app refreshes its workspace catalog after each successful `instrument.save`, `instrument.copy`, `instrument.rename`, or `instrument.remove`. Undo and redo of a file change also refresh the catalog. If a rename publishes the new folder but cannot remove the old one, the app refreshes the catalog and logs both IDs. The next frame shows the change in `app.instruments` and makes it available to `app.launch`, even while a library instrument runs.

In place of a library instrument's epoch, services and binary, the Inspector shows a blueprint-based instrument's kind, the blueprint's format version, its numbers of panels and sources, and its blueprint file. The file is relative to the workspace for an instrument saved there, and otherwise has the home folder written `~`.

`CALIPER_HOME_AFTER` goes Home from the blueprint page as from other pages. `caliper shot` draws the same page ([`caliper shot`](../reference/shot-and-serve-commands.md#caliper-shot)). `panel.render` draws one panel of the open blueprint on a canvas of its own. With `--api`, a saved instrument of the workspace also opens in Caliper Web at the link that the app prints: `http://127.0.0.1:<port>/v0/blueprint?token=<viewer token>&instrument=<id>` ([Caliper API](../agents/http-api.md#get-v0blueprint)). The browser page draws the same layout and look from the data that the app sends.

## Command Script

A testing and demo aid drives the session without Caliper API. `CALIPER_COMMAND_SCRIPT` names a file of JSON lines, one command each, such as `{"name": "blueprint.new", "args": {"title": "Board"}}`. The origin is `ui` unless a line gives another. The script skips empty lines and lines that start with `#`. The app, `dev` and `shot` read the variables only when they start.

When the workspace is open, the commands run one after another through the command queue, as a client's commands do. If `CALIPER_COMMAND_RESULTS` names a file, each result goes there as one JSON line: `{"line", "name", "id", "ok", "result"}`, or with `error` in place of `result`. The last line is `{"done": true, "commands", "failed"}`. Standard error ends with `[session] script done: <n> commands, <m> failed`. With a script, the workspace opens after the first frame even when it is the default, and `shot` keeps drawing frames until the script is done.

A command can ask for the person's approval. Examples are a destructive command and, from `mcp` and `agent`, an edit of the open blueprint under review. Such a command never holds the script. Its result is `command.needs_approval` with the approval id, the approval stays pending, and the script goes on. A line with `"approve": true` approves its command as the person would, when it asks. Its result then carries `"approved"` with the approval id.

A script may approve as the person does, so it runs only where nobody watches a window. These places are the [hidden window](../reference/cli.md#hidden-window) (`--hidden`, with the app or `dev`) and `shot`. An app with a visible window ignores the script. It says so on standard error with a `[session]` line, and lists "command script refused" in Activity.
