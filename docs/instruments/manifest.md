# Manifest

Every instrument ships a manifest, a TOML file named `<stem>.caliper.toml`. Caliper App parses it before it loads any code. The manifest declares the instrument identity, the Instrument ABI epoch of a library build, an optional minimum host version, and required framework services. The app is strict about required fields and their formats, and lenient about everything else.

The key `[instrument].kind` declares how the instrument is built. The default, `"library"`, is an instrument written in C++ as a shared library that the app opens and calls. The value `"blueprint"` is an instrument written as a blueprint file with no library, which the app draws as a page and never executes. [Blueprint-Based Instruments](#blueprint-based-instruments) describes the manifest for `kind = "blueprint"`, and the rest of this page describes the manifest for `kind = "library"`.

## Search Order

For an instrument with a library, the manifest is a sidecar file in the same folder as the library, and the two share a stem. For an instrument with the stem `mnist`, the folder holds:

```text
mnist.caliper.toml
libmnist.dylib           (macOS; the library prefix is `lib`)
mnist.dll                (Windows)
libmnist.so              (Linux)
```

The layout is flat. One folder holds any number of library instruments, and there are no subfolders or bundles. The loader parses each file that ends in `.caliper.toml` and looks beside it for the library, with or without the `lib` prefix. Caliper App shows a library manifest without its library as a failed instrument.

The app scans these folders at startup, in this order:

1. The development folders: the `caliper dev` folder and those given with `--instruments <dir>`, then those in `CALIPER_INSTRUMENT_PATH`.
2. The user instruments folder, `instruments/` under the app-data root.
3. `instruments/` next to the `caliper` executable.

The app also finds blueprint-based instruments one folder down, as [Blueprint Search Order](#blueprint-search-order) says.

To install a library or blueprint instrument into the user instruments folder, run `caliper install <folder>`. For a library instrument, you can also put its manifest and library in that folder directly. When several folders hold copies of one instrument id, the app loads one of them, as [Several Copies of One Instrument](../development/compatibility-and-epochs.md#several-copies-of-one-instrument) describes. [Caliper CLI](../reference/cli.md#search-order) gives the search order in full, and [Folders and Environment](../reference/folders-and-environment.md) gives the folders on each platform.

## Schema

| Section        | Key         | Type              | Required | Meaning                                                                 |
|----------------|-------------|-------------------|----------|-------------------------------------------------------------------------|
| `[instrument]` | `id`        | string            | Yes      | Lowercase reverse-DNS identity, e.g. `ai.caliperapp.mnist`. See [Instrument IDs](#instrument-ids). |
| `[instrument]` | `name`      | string            | Yes      | Human-readable display name. Must be non-empty.                         |
| `[instrument]` | `version`   | string            | Yes      | Instrument version, strict semver `x.y.z` (three numeric parts).        |
| `[instrument]` | `summary`   | string            | No       | Short one-line description shown in the landing screen's Inspector.     |
| `[instrument]` | `tag`       | string            | No       | Free-form category label, e.g. `EDA`. Shown in the Instruments table, which sorts by it by default. |
| `[instrument]` | `kind`      | string            | No       | `"library"`, the default, for an instrument with a library, or `"blueprint"` for an [instrument written as a blueprint](#blueprint-based-instruments). Any other value is a manifest error. |
| `[compat]`     | `abi_epoch` | integer           | Yes      | Instrument ABI epoch of the build. Must be an integer ≥ 1.              |
| `[compat]`     | `min_host`  | string            | No       | Minimum host compatibility version, strict semver `x.y.z`. Omit for no floor. |
| `[compat]`     | `torch`     | string            | No       | Exact libtorch version the instrument was built against, e.g. `"2.5.1"`. Present only for instruments that link libtorch. |
| `[services]`   | `required`  | array of strings  | No       | Service IDs the instrument cannot run without, e.g. `["caliper.ui.v1"]`. |
| `[services]`   | `optional`  | array of strings  | No       | Service IDs the instrument uses if present, e.g. `["caliper.log.v1"]`.  |
| `[build]`      | `sdk`       | string            | No       | Caliper SDK version that built the instrument. Written by the build.    |
| `[build]`      | `ui_stack`  | string            | No       | Hash of the UI stack the instrument was compiled against: the ImGui version, the checked-out commits of ImGui, ImPlot, ImPlot3D and ImGuiFileDialog, `imconfig.h` and the UI-stack definitions. Written by the build. See [UI-Stack Hash](sdk-package.md#ui-stack-hash). |
| `[data]`       | `schema`    | integer           | No       | Version of the instrument's stored data. Must be an integer ≥ 1.        |

Notes:

- **Strict semver** means exactly three dot-separated numeric parts. Caliper App rejects `1.0` and `v1.0.0`.
- **Unknown keys and tables are ignored.** The app skips extra fields, such as `authors` or a whole `[future]` table. Thus manifests for newer schema revisions still load on older hosts.
- **A missing or malformed required field is a hard error.** The app lists the instrument as `FAILED` on the landing screen, under the manifest file name, and does not load it. The Inspector shows the reason.
- **`[services].required` is checked twice.** Caliper App checks this list before loading. After loading, it checks the `required_services` of the binary (the `.services` of the `CALIPER_INSTRUMENT` macro). The app refuses the instrument if the binary requires a service that the manifest omits and the app lacks. Keep the two lists the same.
- **`[compat].torch` must match exactly.** Caliper App refuses the instrument when the value differs from the libtorch version that the app provides, or when it provides no libtorch. `caliper_add_instrument(... TORCH)` writes the key into the built manifest. A value that is not a non-empty string is a manifest error. See [Instrument Versions and Requirements](../development/compatibility-and-epochs.md#instrument-versions-and-requirements).
- **The `[build]` table is written by the build, never by hand.** `caliper_add_instrument()` adds the table to a copy of the manifest beside the built library. It refuses a source manifest that already has the table ([Stamped Manifest](sdk-package.md#stamped-manifest)). Caliper App shows `sdk` in the Inspector and never compares it. The app refuses the instrument unless `ui_stack`, when present, is a non-empty string equal to the hash of the app. See [Caliper SDK Version](../development/compatibility-and-epochs.md#caliper-sdk-version).
- **`[data].schema` versions the instrument's stored data.** Caliper App refuses an instrument whose schema is lower than the highest schema that opened its data folder. It never checks an instrument without the key. A value that is not an integer of at least 1 is a manifest error. See [Stored Data Versions](../development/compatibility-and-epochs.md#stored-data-versions).

## Blueprint-Based Instruments

An instrument written as a blueprint is a folder that holds its manifest and its blueprint, and no library. The blueprint is a TOML file of sources, panels, controls, state and a layout, in version 4 of the blueprint format (`caliper_blueprint = 4`). The manifest is the sole source of a blueprint instrument's ID because version 4 blueprints carry no `id` key. The builder's `instrument.save` command writes a blueprint-based instrument into a workspace as `instruments/<id>/<id>.caliper.toml` and `instruments/<id>/<id>.blueprint.toml`:

```toml
[instrument]
id = "local.attention-entropy"
name = "Attention entropy"
version = "0.1.0"
summary = "Entropy of each attention head while the model trains."
kind = "blueprint"
blueprint = "attention-entropy.blueprint.toml"
```

The keys have the same meaning as for a library instrument, with these differences:

| Section | Key | Required | Meaning for `kind = "blueprint"` |
|---|---|---|---|
| `[instrument]` | `id`, `name`, `version` | Yes | As for a library instrument. The id follows the same [rules](#instrument-ids). |
| `[instrument]` | `summary`, `tag` | No | As for a library instrument. |
| `[instrument]` | `kind` | Yes | `"blueprint"`. |
| `[instrument]` | `blueprint` | Yes | The blueprint's file name, in the same folder as the manifest. It is a plain file name: not empty, not `.` or `..`, at most 255 bytes, with no `/`, `\`, `:` or control character. |
| `[compat]` | `min_host` | No | As for a library instrument: a host older than it refuses the instrument. The `[compat]` table itself is optional. |
| `[compat]` | `abi_epoch`, `torch` | Refused | An instrument with `kind = "blueprint"` has no library, so there is no binary to check. Either key is a manifest error. |
| `[build]` | any | Refused | The build of a library writes this table. Its presence is a manifest error. |
| `[services]` | any | Refused | An instrument with `kind = "blueprint"` calls no service. The table's presence is a manifest error. |
| `[data]` | `schema` | Refused | An instrument with `kind = "blueprint"` keeps no data of its own, and Caliper App gives it no data folder. The table's presence is a manifest error. |

Caliper App refuses keys that only a library can honor and does not ignore them. Thus a library manifest with `kind = "blueprint"` added by mistake is never taken for a blueprint-based instrument. A manifest without `kind`, or with `kind = "library"`, is an instrument with a library, and a `blueprint` key in it is an unknown key.

A blueprint names the version of the blueprint format that it needs with the key `caliper_blueprint`, written before its first table, as `caliper_blueprint = 4`. The app reads that line when it lists the instrument. It refuses a version that it cannot read (see [Refusal Messages](../reference/refusal-messages.md#blueprint-based-instruments)).

### Workspace Instrument IDs

A workspace names its instruments with workspace ids, `[a-z][a-z0-9_-]{0,63}`, which name their folders and files. A manifest id has no `_`. Thus `instrument.save` writes the manifest id `local.<id>`, with each `_` of the workspace id replaced by `-`. For example, the workspace instrument `loss_view` is the instrument `local.loss-view` in its folder `instruments/loss_view/`. The loader never compares the folder name with the manifest id.

A caller can name another manifest id with the `manifest_id` argument of `instrument.save`, for example `ai.caliperapp.circuit-trace`. The argument follows the rules of [Instrument IDs](#instrument-ids), and `instrument.save` refuses a manifest id that another instrument of the workspace has. An overwrite without `manifest_id` keeps the manifest id that the saved instrument has.

### Saved Instrument Commands

The Copy dialog requests the occupied workspace IDs with `instrument.list {"include_occupied":true}`. The optional `occupied_ids` result includes reserved names and folders without a saved blueprint.

Use `instrument.copy {"from":"class_separation","id":"my_tour"}` to copy the saved blueprint and manifest in the same workspace. Add the optional `title` argument to set the display name in both the blueprint and the manifest. Without this argument, the copy keeps the source name. One Undo removes the copy.

The copy gets the manifest ID `local.my-tour` and uses the same pieces and run. The open document keeps its ID and its unsaved edits. Use `instrument.open {"id":"my_tour"}` to open the copy.

Use `instrument.rename {"id":"my_tour","to":"digit_view"}` to change the workspace ID. The manifest ID stays the same. An open document follows the new path and keeps its edits. Copy and rename require an unused destination ID.

Use `instrument.remove {"id":"digit_view"}` to remove both saved files. If that instrument is open, the document stays open as an unsaved draft. Undo restores both file texts and attaches the draft to its folder again. Rename and remove refuse a folder that contains extra files.

Each of these three commands requires approval when an agent requests it. Each command supports undo and redo. Each command keeps its own undo record when the caller reuses a merge key. If the saved files change after a step, history refuses to replace the changed files.

Copy, rename, remove, and save require valid UTF-8 in both saved files. An agent’s overwrite approval covers the saved manifest, the saved blueprint, and the open draft. If any of them changes before the overwrite, the agent needs a new approval.

### Bundled Originals

When the app materializes a built-in or installed demo workspace, it refreshes the bundled files. It then writes their relative paths and SHA-256 digests to `.caliper-bundled-files.json`. An update replaces a bundled file only when the file still has its listed digest, or when it holds the new bundled bytes already because an earlier update stopped before it wrote the list. A file with other content is your change, and the update skips the instrument or piece version that holds it. The instrument folder determines protection even if a file changes on disk. Save, rename, and remove refuse a bundled original with `instrument.read_only`. Copy the original to an unused ID to keep your changes across demo launches.

Each row of `instrument.list` has an `origin` of `bundled` or `user`. The `read_only` field is true for a bundled original. The `dirty` field is true when that instrument is open and has unsaved edits. A workspace without the bundled file list treats its instruments as user files. An unreadable or invalid list prevents the session from listing or changing saved instruments.

An update of the app can remove an instrument from a demo. When you open the demo after the update, Caliper compares the folder of that instrument with the list. If the folder holds exactly the listed files, each with its listed digest, the folder is only a copy of bundled files, and Caliper deletes it. The files `.DS_Store`, `Thumbs.db` and `desktop.ini`, which a file browser writes, do not count as changes. Caliper deletes nothing if a file differs, if the folder has an extra file, a link or an entry that Caliper cannot read, or if Caliper cannot check the folder.

Caliper never shows a partial instrument. It first renames the folder to `instruments/.staging/caliper-removing-<id>`, which the instrument scan does not read, and checks it again. A folder that changed in that time moves back. Only then does Caliper delete the files that still have their listed digest. If the app stops in the middle, the next start of the app or the next publish of the demo resolves the folder in staging: a folder that matches its listed digests is deleted, and any other folder moves back to `instruments/<id>` as your own instrument. The list keeps the entries of the instrument until the delete has finished.

If you changed, added or removed a file in the folder before the update, the folder stays in place as your own instrument. Activity shows each folder that Caliper deleted and each folder that stayed. A workspace without the bundled file list deletes no folder.

Caliper records each deleted instrument as a member of the list named `.caliper-removed/<id>`, with the SHA-256 digest of the ID as its value. Older builds read this member as a file entry and ignore it. When a saved session restarts, an open blueprint of such an instrument that has no unsaved edits does not return, and its undo and redo steps are removed. If you delete an instrument folder yourself, the open blueprint stays as an unsaved document that you can save again. Caliper removes the member when the folder exists again or when the demo has the instrument again.

### Blueprint Search Order

The loader looks for blueprint-based instruments in the folders of the [search order](../reference/cli.md#search-order), in two places:

- A manifest of kind `"blueprint"` directly in a searched folder, as for a library instrument. This is how `caliper check <folder>` takes the folder of one blueprint-based instrument.
- A manifest of kind `"blueprint"` one folder down, in `<folder>/<name>/`. This is how a workspace keeps its instruments.

Outside a workspace, the loader does not look at any other manifest one folder down, because library instruments are flat. It skips folders whose names start with `.` and folders that are symbolic links. It also skips the folders after the first 4096 in one searched folder.

Run `caliper install <folder>` to install a blueprint instrument into `<user instruments>/<stem>/`. The command copies `<stem>.caliper.toml`, its blueprint file, and any optional `assets/<stem>` folder.

A host with an open workspace also searches the workspace's `instruments/` folder, after the development folders and before the user instruments folder. A workspace is data that anyone may hand to the user, so that folder holds blueprint-based instruments only. Caliper App lists a library instrument manifest there, at any depth that the loader inspects, as refused and never opens its library.

The app applies size limits before it parses a manifest one folder down or in a workspace folder. It limits the manifest to 64 KiB and each dotted key to 32 parts. The blueprint file must be a regular file in the manifest's folder, not a symbolic link, and at most 512 KiB, the limit of the blueprint format. When it lists the instrument, the app reads only the first lines of the blueprint, up to `caliper_blueprint`. It parses and validates the whole blueprint when the instrument is launched or checked with `caliper check`.

## Instrument IDs

The `id` names the instrument's data folder (`data/<id>/` under the app-data root). Thus it has a form that is always a single, safe path component:

- Only lowercase letters, digits, `.` and `-` (`[a-z0-9.-]`).
- Dot-separated segments, none empty: no leading or trailing dot, no `..`.
- At most 128 characters.

`ai.caliperapp.mnist` is valid. `Dev.Example.App` (uppercase), `dev.example.my_app` (underscore), `dev/app`, `a..b` and `../../escape` are not. A manifest with an invalid id is listed as `FAILED` with the message `instrument.id is not a valid instrument id (lowercase reverse-DNS, [a-z0-9.-]): <id>` (see [Refusal Messages](../reference/refusal-messages.md#failed-messages)). Caliper App creates no data folder for it.

## Worked Example

The minimal manifest below is the one that the **Hello World** fixture instrument ships. The page embeds it from the source, so it cannot drift:

```toml
--8<-- "examples/hello_world/hello_world.caliper.toml"
```

See [Hello World](hello-world.md) for a full walk of this instrument, and [MNIST Example](mnist-example.md#manifest-and-build) for a LibTorch manifest with required and optional services.
