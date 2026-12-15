# Caliper API

Caliper API is the HTTP interface to Caliper App. It lists instruments, launches an instrument, accepts data streams over the [Caliper Net](../reference/wire-protocol.md), and returns captures of the frame the app draws. It also runs command layer operations for blueprints, loaders, and sources with undo, journaling, and approvals, and it serves Caliper Web for blueprint-based instruments. The HTTP interface listens on `127.0.0.1` only, and tokens protect every request. It stays off unless the app starts with `--api` or the [side chat or Open in browser starts it](#app-startup).

Frame capture works in the app window on Metal and in windowless mode, `caliper shot --api`. Command endpoints exist in the app, `caliper dev`, and `caliper shot` when built with `CALIPER_WITH_BUILDER`. A build without the builder answers 404 on them, and `caliper-mcp` reads that as an app without a command layer. The Windows build refuses `--api`, as [Caliper CLI](../reference/cli.md#windows-limits) describes.

| Method and Path | Function |
|---|---|
| `GET /v0/info` | Host version, Instrument ABI epoch, services, and Caliper SDK version |
| `GET /v0/instruments` | Instruments that the app lists, matching `caliper list` |
| `POST /v0/instruments/{id}/launch` | Opens that instrument page |
| `GET /v0/capture.png` | Frame that the app draws, as a PNG |
| `GET /v3/stream` | WebSocket for the Caliper Net wire protocol, with the app as hub, at the protocol path |
| `GET /v0/stream` | Same WebSocket under the HTTP interface prefix |
| `GET /v0/commands` | Command layer descriptor table |
| `POST /v0/commands/{name}` | Runs one command with JSON body arguments and returns its result |
| `GET /v0/approvals/{id}` | Outcome of a command that required approval |
| `GET /v0/blueprint` | Caliper Web page for blueprint-based instruments |
| `GET /v0/blueprint/{file}` | One of the three WebAssembly view files loaded by the browser page |
| `POST /v0/session` | The browser page exchanges the launch code of its link for the browser session token |
| `DELETE /v0/session` | The browser page ends its browser session when it closes |

## Startup

`--api` enables Caliper API for the app, `caliper dev`, and `caliper shot`. The environment variable `CALIPER_API=1` does the same. `--api-port <n>` sets the port, from 0 to 65535, and requires `--api`. Without it, the HTTP interface listens on port 7341, and 0 selects any free port. `--api-token-file <file>` gives the app your session token in a file ([Token File](#token-file)). [Caliper CLI](../reference/cli.md#caliper-api) lists the options.

```sh
caliper --api
caliper dev build --api --api-port 0
caliper shot --instruments build --launch com.example.my-viewer --frames 216000 --out page.png --api
```

When the HTTP interface listens, the process prints the address and **your session token**. It also writes the address and a token for outside agents to the **connection file** (`api.json`):

```text
[api] Caliper API on http://127.0.0.1:7341/v0 with the session token <token> (agents read <API file>, whose commands are reviewed)
[api] Instruments in a browser at http://127.0.0.1:7341/v0/blueprint?token=<viewer token>&instrument=<id>
```

The session token on the first line is yours. Commands sent with it run as origin `api` without review, and on the stream it may control a run when the app allows control. The app writes this token to no file. A program that must act without review reads it from this line, or from your token file, for example through `CALIPER_API_TOKEN` in [Worked Examples](#worked-examples). The second line gives the link for the [blueprint page](#get-v0blueprint) with the viewer token, which opens that page alone.

**Commands sent with the token in `api.json` require review.** An outside agent reads `api.json` through [Caliper MCP](mcp-server.md) (`caliper-mcp`) or directly. Its token runs commands as origin `mcp`. Each change to the open blueprint waits for your review in the app, and each command that deletes or overwrites saved data waits for your approval ([Command Origin](#command-origin)).

The connection file is `api.json` in the app-data folder ([Folders and Environment](../reference/folders-and-environment.md)). The process writes it with mode 0600, thus only its owner can read it. The process deletes it on exit, as `caliper serve` deletes its hub file. It holds one JSON object:

| Key | Value |
|---|---|
| `version` | 1 |
| `pid` | Process id |
| `port` | Port that the HTTP interface listens on |
| `token` | Outside-agent token, not your session token. Commands run as `mcp` under review. Stream connections only watch |
| `url` | `http://127.0.0.1:<port>/v0` |
| `stream_url` | `ws://127.0.0.1:<port>/v3/stream`, without the token |
| `blueprint_url` | `http://127.0.0.1:<port>/v0/blueprint?token=<viewer token>`, the blueprint page. Add `&instrument=<id>` to open a saved instrument |

Every token that the app makes is fresh for each run. Each such token has 32 characters from `A-Z`, `a-z`, `0-9`, `_`, and `-`, built from 24 random bytes. A session token from your [token file](#token-file) is the token that you wrote. If the port is busy, the app starts without the HTTP interface and reports the failure on standard error and in Activity, while `caliper shot` exits with 1. While the HTTP interface runs, the status bar on every page shows its address, such as `api 127.0.0.1:7341`.

### Token File

Without `--api-token-file`, the app makes a new session token for each run and prints it on the start line. Thus the token goes into each log that keeps the output of the app. To keep the token out of the output, give it to the app in a file with `--api-token-file <file>`. The first line of the file holds the token, which has 22 to 128 characters of `A-Z`, `a-z`, `0-9`, `_`, and `-`. On macOS and Linux, the file must not be readable or writable by other users (`chmod 600`). These are the rules of `caliper serve --token-file` ([`caliper serve`](../reference/shot-and-serve-commands.md#caliper-serve)).

```sh
(umask 077 && python3 -c "import secrets; print(secrets.token_urlsafe(16))" > api-token)
caliper --api --api-token-file api-token
```

A relative `<file>` starts from the working folder of the command. The app reads the token at startup and never prints it. The start line names the file by its absolute path instead:

```text
[api] Caliper API on http://127.0.0.1:7341/v0 with the session token from <file> (agents read <API file>, whose commands are reviewed)
```

The option requires `--api`. If the file is missing, holds no valid token, or other users can read it, the app starts without the HTTP interface. It then writes the reason to standard error and to Activity, as for a busy port, and `caliper shot` exits with 1. The app still makes a new viewer token for the second line in each run.

Do not give the same file to `--api-token-file` and to `caliper serve --token-file`. `caliper serve` prints its token on its `viewers` line and writes it to `hub.json`, which producers read.

### App Startup

Two features in the app start Caliper API when the app started without `--api`. The first is the [Side Chat](side-chat.md). The second is **Open in browser** (⌘O) on the blueprint page ([Builder Pane](../builder/builder-pane.md#browser-preview)), which opens a saved instrument in Caliper Web. In both cases, the HTTP interface follows `--api` rules, and no setting changes its address or port. The app reports startup in Activity and on standard error. On standard output, it prints the start line of `--api`. An HTTP interface started with `--api` stays untouched, and neither feature starts a second server or stops it.

**Side chat startup.** The side chat starts the HTTP interface on your first message. The chat agent does not read `api.json`. Each agent session receives its own connection file, `api-agent-<pid>-<n>.json` in the app-data folder, with identical keys and mode 0600. Its token runs commands as origin `agent`, thus blueprint edits wait for your review. The app revokes that token and removes the file when the session ends. The Caliper AI sidecar receives its own connection file in the same way. When the chat agent ends, the side chat stops the HTTP interface it started and removes the connection file. If Open in browser issued a link from that instance, the HTTP interface stays active until the app quits.

**Open in browser startup.** ⌘O starts the HTTP interface if it is off. Then it opens the instrument link in the default browser:

```text
http://127.0.0.1:<port>/v0/blueprint?token=<launch code>&instrument=<id>
```

The link carries a single-use launch code, never your session token, the token from `api.json` or the viewer token. The page exchanges the code once for the [browser session](#browser-session), which acts as you do in the app. Before starting the HTTP interface, the app refuses in a build without Caliper Web or for an invalid workspace instrument id. A valid id starts with a lowercase letter followed by at most 63 lowercase letters, digits, `_`, or `-`. If the browser fails to launch, the code ends at once, and an HTTP interface started only for this request stops again.

The code is dead after its exchange, after 60 seconds, and when a new link replaces it. The app hands the link to the browser in its own process through Launch Services, thus the code is on no command line that other programs can read. Open in browser runs on macOS only in this beta, because the other systems open a link from a command line. A program on this machine that reads the link before the page uses it, for example from a browser history, can exchange the code first. Your page then exchanges the same code a second time, which the app refuses, and that second exchange ends the session that the first one opened. Your page shows Access refused. After the exchange or the 60 seconds, the link opens nothing.

An HTTP interface started for Open in browser stays active until the app quits, because an open browser page continues to read data.

A hidden app opens no browser. A test supplies `CALIPER_TEST_OPEN_URL`, a file where the app appends the link instead ([Host Variables](../reference/folders-and-environment.md#host-variables)). Without it, a hidden app refuses and starts no HTTP interface.

## Windowless Mode

`caliper shot` draws an instrument page into an offscreen canvas with nothing on screen ([`caliper shot`](../reference/shot-and-serve-commands.md#caliper-shot)). With `--api`, it serves Caliper API while it draws frames, acting as the app without a window. `--frames` sets the run length, and SIGINT (Ctrl-C) or SIGTERM ends frames early. It then writes its image, stops the HTTP interface, removes `api.json`, and exits with 0. A capture reads the offscreen canvas at the end of a frame.

## Security

Every request passes the same checks as the stream ([Upgrade Request](../reference/wire-protocol.md#upgrade-request)):

- The server listens on `127.0.0.1` only.
- The `Host` header must be `127.0.0.1:<port>` or `localhost:<port>` with the server port. The HTTP interface refuses anything else with 403 to block DNS rebinding.
- An `Origin` header, when present, must match an origin the protocol accepts: `null`, an `http` or `https` origin on `127.0.0.1`, `localhost`, or `[::1]`, or `vscode-webview://`. The HTTP interface refuses any other origin with 403.
- Every request must carry a valid token: your session token, the token from `api.json`, an agent token, or (for the blueprint page) the viewer token or a token of the [browser session](#browser-session).

A request sends its token in an `Authorization: Bearer <token>` header. A `GET` request may pass it as the query parameter `token` instead, which WebSocket clients and browser links use. A `POST` request accepts only the header, thus state-changing requests never place a token in the URL. The server compares the token in constant time against every active token. It refuses a missing, wrong, or revoked token with 401 and `WWW-Authenticate: Bearer`. On the stream it answers 403 as the wire protocol specifies, and the viewer token never opens the stream.

The HTTP interface serves no arbitrary file named by a request. It serves the built-in blueprint page and the three fixed view files, and it runs no arbitrary code. Command layer operations edit blueprints, loaders, and sources as data. Any command that deletes or overwrites saved data, or runs a Python loader, waits for approval in the app. Only you decide an approval in the app, or in your [browser session](#browser-session) with `approval.decide` for run starts from that page. Every other token is refused `approval.decide`, and `run.fork` refuses until the Training Debugger arrives.

Only `POST /v0/commands/{name}` accepts a body, and the HTTP interface refuses any other request with a body with 413. Launch accepts only an instrument id listed by the app loader. A command request takes only its path, body, token origin, and the `X-Caliper-Group`, `X-Caliper-Turn`, and `X-Caliper-Preview` headers. No other header reaches the command layer or journal. The server logs no token, and the start line shows your session token only when the app made it ([Token File](#token-file)). Every response sends `Cache-Control: no-store` and `X-Content-Type-Options: nosniff`. Only the MCP connection stays open after its response.

**Viewer token.** A request with the viewer token may only call `GET /v0/blueprint`, `GET` the three view files, and `POST /v0/commands/{name}` for the four read commands of the page: `blueprint.get`, `instrument.list`, `panel.data`, and `page.snapshot`. The HTTP interface refuses every other route with 403, stream routes included. Its commands run from origin `viewer`, and the server refuses any `X-Caliper-Origin` other than `viewer` with 400. The command layer runs only read-only commands from that origin and refuses others with `command.not_allowed`.

### Browser Session

The browser session has three tokens, and the app holds one browser session at most:

- The launch code of the Open in browser link opens `GET /v0/blueprint`, which does not use it up, and `POST /v0/session`, which uses it up.
- The browser session token runs from origin `ui`, as the app's own UI does. It comes only in the `Authorization` header. Thus the page keeps it in its memory and never puts it in an address. It runs only the commands of the app's own instrument page, project tabs and review cards, and the run commands, listed below. It also reads `GET /v0/approvals/{id}` and the page, and it ends its session with `DELETE /v0/session`.
- The asset token opens only the three view files, in the query of their addresses.

Every other route and command is refused with 403, and the stream refuses all three tokens. When a request with one of them carries an `Origin` header, it must be the server itself (`http://127.0.0.1:<port>` or `http://localhost:<port>`), not another loopback page. The session ends, and its tokens answer 401 on every route at once, in these cases:

- You open a new link with Open in browser.
- You quit the app.
- The page unloads for good, a reload included, and sends `DELETE /v0/session`. A page that the browser keeps in its back-forward cache keeps the session.
- The code of its link comes to `POST /v0/session` a second time within the code's 60 seconds. After that time, the code is only refused, thus an old link in a browser history ends no session.

A command that waited for the frame thread when the session ended is refused with 401. A page that vanishes without an unload keeps the session until one of the other cases, but its token was in that page's memory only. A reloaded page shows Access refused, and it says to open the page again with Open in browser. The app has no control yet that takes the page back from the browser.

The browser session token runs these commands, which match what the app's own UI writes or reads:

| Family | Commands |
|---|---|
| Transport and cursor | `cursor.get`, `cursor.set`, `cursor.step` |
| Run controls | `run.state`, `run.pause`, `run.set_param`, `run.action` |
| State, controls and picks | `state.get`, `state.set`, `control.set`, `selection.get`, `selection.set` |
| Page data and piece evaluations | `blueprint.get`, `panel.data`, `page.snapshot`, `run.eval` |
| Run commands | `run.list`, `run.start`, `run.fork`, `run.stop` |
| Project tabs | `instrument.list`, `instrument.open` |
| Review cards | `approval.decide` |

A start of a run waits for a card in the app approval tray, also from a browser session. The Runs panel is hidden in the beta, and the browser page has no control for this command. The browser page can approve such a card only when it asked for that start in the same session. The Training Debugger adds run forks. Until then, `run.fork` refuses and shows no card. Every other card, such as an agent's loader run, an instrument write or the review of an edit, waits for you in the app. Thus no blueprint or saved instrument edit, file or workspace write, loader, intervention or trace runs from the browser session.

### Command Origin

The origin of a command decides what the app reviews. The server derives origin from the request token, never from a header:

| Token | Location | Origin | Review | Stream Access |
|---|---|---|---|---|
| Your session token | Start line, or your [token file](#token-file) | `api` | None for blueprint edits. Destructive commands answer `command.needs_approval` at once | Watches, streams runs in, and controls runs when allowed |
| Token in `api.json` | `api.json` | `mcp` | Blueprint edits wait for review, and destructive commands wait for approval | Watches only |
| Agent session token | `api-agent-<pid>-<n>.json` | `agent` | Same as `mcp` | Watches only |
| Viewer token | Blueprint page link | `viewer` | Reads only | Refused |
| Browser session token | Memory of the browser page | `ui` | None, as for the app's own UI. A run start waits for a card, and `run.fork` refuses until the Training Debugger arrives | Refused |

The HTTP interface ignores `X-Caliper-Origin` for every token except the viewer token, thus no client can spoof an origin.

**Agent permissions.** The chat agent and clients that use `api.json` each have a mode set in the app:

- Ask: the default review rules above.
- Accept edits: edits of the open blueprint apply at once while staying journaled and undoable.
- Read only: reads, dry runs, and preview edits run. Every other change answers `command.denied` with an explanation.
- Allow all: commands that would wait for an approval card run at once. An overwrite of a saved instrument and the replacement of a blueprint with unsaved changes still wait for your card. The app saves the mode until you choose another.

Modes do not govern Caliper AI in its widget role, your session token, or the viewer token. No endpoint and no command reads or sets a mode or rule. In every mode, an overwrite of a saved instrument and the replacement of a blueprint with unsaved changes still wait for your card, and no saved rule lets a Python loader run.

## Endpoints

### `GET /v0/info`

Returns what `caliper info` prints as JSON. `version` gives the Caliper version. `host` gives the app's host compatibility version, which `[compat].min_host` checks. `sdk`, `libtorch`, and `ui_stack` are `null` when unknown or absent.

```json
{"abi_epoch":4,"host":"0.6.0","libtorch":"2.5.1","sdk":"0.3.0","services":["caliper.artifacts.v1","caliper.data.v1","caliper.log.v1","caliper.ui.v1"],"ui_stack":"03c557182adc5cd9","version":"0.1.0"}
```

### `GET /v0/instruments`

Returns what `caliper list` prints for discovered instruments in the same order: search order, then id, then highest version first. The fields carry these values:

- `status` is the word that `caliper list` prints, such as `READY`, `ACTIVE` for the open instrument, `REFUSED`, or `SHADOWED`.
- `kind` is `library` for a compiled library instrument or `blueprint` for an [instrument written as a blueprint](../instruments/manifest.md#blueprint-based-instruments).
- `reason` is the text printed under the instrument by `caliper list`. It is empty for a `READY` instrument.

```json
{"instruments":[{"folder":"/path/to/build/instruments","id":"com.example.my-viewer","kind":"library","reason":"","status":"ACTIVE","version":"0.1.0"}]}
```

### `POST /v0/instruments/{id}/launch`

Opens the page for the instrument with that manifest id, matching a click on its landing screen row. The app tears down any open instrument first while keeping an attached live session intact. If the new instrument fails to launch, the app stays on the landing screen and reports the reason in Activity.

For an [instrument written as a blueprint](../instruments/manifest.md#blueprint-based-instruments), the page is the blueprint page ([Caliper CLI](../reference/cli.md)). The response arrives after blueprint validation, and the page opens a frame or two later via `instrument.open` from the token origin. If the open blueprint has unsaved changes, a launch from `mcp` or `agent` waits on an approval card in the app. That response returns at once with `status` `PENDING_APPROVAL` instead of `ACTIVE` and a `note` that explains the wait. A denial leaves the open blueprint unchanged.

```json
{"already_open":false,"id":"local.attention-entropy","note":"Accepted, not open yet: opening it would replace the open blueprint's unsaved changes, so it waits for the person's approval in the app. blueprint.get names the open blueprint once it has opened; if the person denies it, the open blueprint stays as it is.","status":"PENDING_APPROVAL","version":"0.1.0"}
```

During an `instrument.list` or `piece.list` scan, the app can check the open blueprint for unsaved changes. If a long command blocks blueprint reads, the status is `PENDING`. The open then waits for that command and, if needed, for approval. On macOS, a library launch also answers `PENDING` until its host supplies the first complete frame. `GET /v0/instruments` then reports `ACTIVE`. Other completed launches answer `ACTIVE`. A launch with your session token opens a blueprint at once, and ⌘Z restores the unsaved blueprint.

```json
{"already_open":false,"id":"com.example.my-viewer","status":"ACTIVE","version":"0.1.0"}
```

If a library launch returns HTTP `409` with `{"error":"The previous instrument process is still closing."}`, wait for cleanup and retry. The app keeps the current page open for this response.

| Status | Condition |
|---|---|
| 200 | The app accepted the launch. `ACTIVE` means the page is open. On macOS, `PENDING` means the library host has not supplied its first complete frame. `already_open` is true when the page was already open. |
| 400 | The id is not 1 to 128 characters of lowercase `a-z`, `0-9`, and `-` in non-empty dot-separated segments. |
| 404 | No folder in the search order holds an instrument with that id (`app.instrument_not_found`). |
| 409 | The previous process is still closing. Other launch refusals include the `caliper list` status and reason. Launch failures include the loader reason. |

### `GET /v0/capture.png`

Returns the frame that the app draws as an opaque PNG. The app reads the frame back at the end of the next frame without extra redraws. Behavior depends on the mode:

- In the app window, the PNG matches the presented window frame at framebuffer resolution. Capture works with a hidden window too ([`--hidden`](../reference/cli.md#hidden-window)), which lets tests and agents drive the full app offscreen. On GL and Vulkan renderers, capture answers 501 with the reason.
- In windowless mode, the PNG matches the offscreen canvas at `caliper shot --size` (1600 by 1000 by default).

A capture answers 504 if no frame draws within 5 seconds.

### Wire Protocol Stream

`GET /v3/stream` is the primary WebSocket endpoint for the [Caliper Net](../reference/wire-protocol.md), and `api.json` advertises it in `stream_url`. `GET /v0/stream` is its `/v0/` alias on Caliper API with identical checks. Both paths run the hub of [`caliper serve`](../python/stream-links.md#hub-setup) on the HTTP interface port with the app in the hub role. Producers connect as sessions, and viewers list and attach to sessions under standard hub rules.

Because the stream uses the protocol path, every wire client attaches unchanged: `NetSource` in the app, `caliper-viewer --url`, the attach pane link field, and `<caliper-view>`. Clients pass the token in the URL query. Your session token, the token in `api.json`, and an agent token open the stream, while the viewer token cannot.

```text
ws://127.0.0.1:7341/v3/stream?token=<token>
```

A stream opened with the token from `api.json` or an agent token only watches. It receives data and control state, its `WELCOME` sets `control` false, and the hub answers any `CONTROL` with `forbidden`. Thus an agent cannot pause, step, change a parameter, or run an action directly on the stream. It cannot publish either: the hub answers a producer `HELLO` with `unsupported` and closes with code 4002.

Only a connection opened with your session token may send controls. As with `caliper serve`, the hub forwards controls only when the app started with `--allow-control` beside `--api`. Without it, the hub answers every control with `forbidden` ([Hub Setup](../python/stream-links.md#hub-setup)). Clients that keep every route under the HTTP interface prefix can use the `GET /v0/stream` alias. The stream carries data, viewer events, and (from version 3.1) controls, never host commands.

### `GET /v0/commands`

Returns the command layer descriptor table. Each entry gives a summary, examples, and JSON Schemas for arguments and result. It also flags whether the command mutates, is destructive, runs on the frame thread, or allows agents (`agents`). Its `effect` controls mode treatment: `read` for reads and proposals, `edit` for open blueprint edits, and `change` for other state changes.

`caliper-mcp` and `caliper-agent` build their tool lists from this table. For the token in `api.json` or an agent token, the table omits commands with `agents` false (`history.undo`, `history.redo` and `approval.decide`). The command layer refuses those tokens with `command.not_allowed`, and an agent reverts changes through reviewed edits instead.

```json
{"commands":[{"agents":true,"args":{"additionalProperties":false,"properties":{},"required":[],"type":"object"},"destructive":false,"effect":"read","examples":[{}],"frame_thread":false,"mutates":false,"name":"instrument.list","result":{"...":"..."},"summary":"..."}],"version":0}
```

### `POST /v0/commands/{name}`

Runs the command `{name}`, such as `blueprint.new` or `panel.patch`. The body holds command arguments as a JSON object of at most 1 MiB, with `Content-Type: application/json` and `Content-Length`. The server accepts these headers.

| Header | Meaning |
|---|---|
| `X-Caliper-Origin` | Ignored. Origin comes from the token ([Command Origin](#command-origin)). With the viewer token it must be `viewer` if present. |
| `X-Caliper-Group` | Optional. Consecutive edits with the same group on one MCP connection undo as one step. |
| `X-Caliper-Turn` | Optional turn ID within one MCP connection. The shared token in `api.json` cannot select a turn. |
| `X-Caliper-Preview` | Optional. Id of a stacked preview from `preview.begin`. Open blueprint edits apply to the preview, and `blueprint.get` reads it. |

Each command with the shared MCP token makes its own undo step. On a private MCP connection, an explicit group takes precedence over the turn ID.

When `api.json` sets `mcp_connection` to true, an outside client can open `GET /v0/mcp/connection` with its bearer token. The response body holds a private bearer token for subsequent calls. Keep the first socket open until the client disconnects. Socket closure revokes the private token. Each edit approved after closure gets a separate undo step.

An automatic agent turn starts a new step before another edit would exceed the history byte limit. The history discards older steps when it needs space. A preview checks its argument budget before it accepts each edit. One Undo reverses the whole accepted preview. If the workspace changes before the command body arrives, the app refuses the command.

Caliper MCP sends a private token for each connection and a turn hint when the client supplies one. Without a turn signal, consecutive edits can share one step across prompts. A command from the person, including Undo or Redo, or an explicit group ends the run. The side chat uses its own token and ACP turn boundaries. Each command keeps its approval rule.

The response carries the command layer result envelope with HTTP 200 whether the command succeeded or failed. The server assigns each invocation an id, `api-<n>`.

Commands act on the builder session workspace (`--workspace` or `CALIPER_WORKSPACE`, else `workspace/` in the app-data folder, as [Caliper CLI](../reference/cli.md#workspace) describes). The first command opens the default workspace, and concurrent commands wait for it. If the workspace fails to open, the command answers `command.not_available` with the reason. `GET /v0/commands` needs no workspace. When `instrument.open` succeeds from any origin, the app opens that instrument on the blueprint page. With no blueprint open, `blueprint.get` answers `{"open": false}` rather than an error, and with one open it answers `"open": true` with the blueprint.

```json
{"id":"api-7","ok":true,"result":{"applied":true,"diff":"...","id":"note","warnings":[]}}
{"id":"api-8","ok":false,"error":{"code":"blueprint.no_open_blueprint","message":"...","where":""}}
```

The command layer reports command errors inside the same envelope:

- `command.unknown` for an unknown command name. Thus HTTP 404 always means the app lacks a command layer.
- `command.invalid_args` for schema failures, non-object JSON bodies, or nesting deeper than 64 levels. A null or empty string on an optional argument counts as omitted when its schema excludes that value.
- `command.invalid_invocation` for a malformed group or preview id.
- Any error raised by the command itself.

Request-level faults keep their HTTP status codes ([Errors](#errors)).

**Approval.** A command that deletes or overwrites saved data, or executes a Python loader, requires approval in the app when sent by an agent or program. For origins `mcp` and `agent`, the HTTP interface holds the request for up to 120 seconds while you decide, then answers in one of three ways:

- The command result when approved.
- `command.denied` when denied.
- `command.approval_timeout` when the card expires and withdraws.

A client must allow at least 130 seconds for such calls, as `caliper-mcp` does. For origin `api` (your session token), the request returns `command.needs_approval` at once with the approval id in `approval`, and your program polls `GET /v0/approvals/{id}`:

```json
{"id":"api-9","ok":false,"error":{"approval":"ap-3","code":"command.needs_approval","message":"...","where":""}}
```

A held request blocks no other traffic, and the HTTP interface serves other requests concurrently. Blueprint edits from `mcp` and `agent` wait in the same way.

The app displays each pending approval as a card above the jobs tray on every page. The card shows the origin badge (`MCP agent`, `Side chat`, `Widget agent`, `API`, `App` for your own panels, or `Caliper Web` for the page of your browser session), the command, its target, and the remaining wait time. For a blueprint edit, it shows changed keys with validator warnings and the full diff on demand. For a destructive command, it shows what the command would lose. Choose Approve or Deny, or for rule-eligible commands from the chat agent or `api.json`, choose Allow once, Allow always for this session, or Always allow `<command>`. On the blueprint page, affected panels show REVIEW, and stale cards replace automatically if the blueprint changes. Hidden app tests decide through `CALIPER_TEST_APPROVALS` ([Host Variables](../reference/folders-and-environment.md#host-variables)).

**`approval.decide`.** The command approves or denies one pending card by its id, as the card's Approve and Deny buttons do: `{"approval": "ap-3", "decision": "approve"}` or `"deny"`. It answers at once, the decided command runs or is refused at the next frame, and `GET /v0/approvals/{id}` reads its outcome. An id that no card waits under answers `command.unknown_approval`. Only the app's own UI and the browser session token, both origin `ui`, run it. The browser session token decides only the card of a `run.start` that it sent itself, in the same session, and gets `command.not_allowed` for any other card. The Training Debugger adds run forks. Until then, `run.fork` refuses and shows no card. The command layer refuses `approval.decide` to every other origin with `command.not_allowed`, and the HTTP interface refuses it to the viewer token with 403. The journal records each command of the browser session with `"client": "browser"`.

### `GET /v0/approvals/{id}`

Returns the state of a pending or decided approval `{id}`. `state` takes one of three values:

- `pending` while undecided.
- `decided` after a decision, with the command result envelope in `result`. The app retains the last 64 decisions.
- `unknown` for an unknown or evicted id.

A pending approval also reports the command `name`, `origin`, and `review`. For a blueprint edit under review, `review` holds `{"diff", "warnings"}`: the unified diff of canonical blueprint text and validator warnings. For a pending `run.start`, only the browser session that sent the request receives `{"interpreter": {"path", "source"}}`. Other requests for that review receive null. While a loader runs on the app worker, lookups read the snapshot captured before the loader started and never block.

```json
{"approval":"ap-2","name":"panel.create","origin":"mcp","result":null,"review":{"diff":"--- run42-dashboard.blueprint.toml\n+++ ...","warnings":[]},"state":"pending"}
{"approval":"ap-3","name":"instrument.save","origin":"api","result":null,"review":null,"state":"pending"}
{"approval":"ap-3","result":{"id":"api-9","ok":true,"result":{"id":"dash","manifest":"...","blueprint":"..."}},"state":"decided"}
```

An id must have 1 to 128 characters from `A-Z`, `a-z`, `0-9`, `.`, `_`, `:`, and `-`. The HTTP interface refuses anything else with 400. Approval ids are not secret, and only the user decides.

### `POST /v0/session` and `DELETE /v0/session`

`POST /v0/session` exchanges the launch code of an Open in browser link for the [browser session](#browser-session). The code comes in the `Authorization: Bearer` header, and the request has no body. The first exchange answers:

```json
{"asset_token":"<asset token>","origin":"ui","token":"<browser session token>"}
```

A code that is used, older than 60 seconds or replaced by a newer link answers 401. A second exchange of the code that opened the live session, within the code's 60 seconds, also ends that session, as RFC 6749 (section 4.1.2) asks for a code used twice. After that time, the code is only refused, and the session continues. The viewer token gets `{"origin":"viewer"}` and opens no session, thus the page of the read-only link learns that it reads as before. Any other token answers 403. The page keeps the session token in its memory and removes the code from its address. When the page unloads for good, it sends `DELETE /v0/session` with the session token. That request ends the session and answers `{"ended":true}`.

### `GET /v0/blueprint`

Serves the Caliper JS page for blueprint-based instruments. This single HTML page renders a saved instrument of the open workspace with the layout and appearance of the app blueprint page. It reads the token and instrument workspace id from `/v0/blueprint?token=<token>&instrument=<id>`. When the token is a launch code, the page exchanges it at `POST /v0/session` before it reads, and it reads with the browser session token. Without `instrument`, it lists saved instruments as links under `Instruments`. The response sets a `Content-Security-Policy` locked to its own origin with WebAssembly execution (`'self' 'unsafe-inline' 'wasm-unsafe-eval'`) and `Referrer-Policy: no-referrer`, thus the token never leaks.

The page matches the layout rules of [Blueprint Format](../builder/blueprint-format.md). A layout leaf that names a control takes one 30 px row in a vertical split while other children share the rest. Split `shares` and leaf `min` values match the app. The page labels each series line and legend from `panel.data` and colors lines with the app color key and palette order. The web build generates that palette from C++ constants into `web/src/render/palette.gen.ts`, thus no second list exists.

Each control displays its current state as a disabled widget. Origin `viewer` cannot run `control.set`, `state.set`, `cursor.*`, `intervene.*`, or `run.*`, because those commands modify app state or act on a run. Hover text explains why: `The browser viewer only reads: use the app to change this control.` or `No script is attached.` Readouts show their text, and no control hides.

The page renders scene panel programs with the WebAssembly views of Caliper JS, one module instance per scene panel. The page feeds the module without a stream, thus the viewer token still opens no stream. Each instance validates the pin hash over the files, manifest, imports, and WebGPU compile (`program.browser_refused`). The app serves the three module files beside the page with your session token, the viewer token or the asset token of the browser session in the query:

- `GET /v0/blueprint/caliper-views-loader.js`
- `GET /v0/blueprint/caliper-views.js`
- `GET /v0/blueprint/caliper-views.wasm`

The HTTP interface serves only these three names from one folder, never an arbitrary request path. Each file is at most 64 MiB. The folder comes from `CALIPER_WEB_DIR` if set, otherwise `web/` in app Resources or beside the executable, or `python/caliper/_web` in the source tree where `scripts/build_wasm.py` writes outputs. Without these files, the routes answer 404, and scene panels with programs display "No program views" with the reason.

The WebAssembly module draws each scene panel with the same code as the app. It frames program bounds with the panel starting camera from `view_camera` and `views`. A blueprint change to the starting camera moves a camera that the user has not moved manually. Text labels from program text tables, such as digit columns and confusion grid rows, follow the overlap rules and leader lines of the app.

A click on a program item in the browser produces a local pick with the same fields as the app pick event (`program`, `item`, `step`, `fields`, `index`). The page applies the panel `select` option and pick to its own local copy of state and selection. As a result, any program parameter bound to that state or selection updates locally, and pieces highlight linked selections. Because origin `viewer` cannot run `state.set` or `selection.set`, local picks stay inside the browser page and never modify the app session.

Three features stay app-only. A live scene bound to a scene panel arrives over the stream, which the viewer token cannot open, thus the panel shows "Live scene" and "<name> shows in the app". Plot tooltips and plot zoom also stay app-only.

Live instrument data reaches the browser page only while the app keeps that instrument open: live sources, state and control values, and program resources. Origin `viewer` cannot open an instrument, because it runs no mutating command. When the instrument is closed in the app, a banner says: "The app does not have this instrument open. It shows data when the instrument is open in the app." Panels with offline sources and scene panels with programs show "Instrument not open in the app". While the instrument is open, offline sources show "Source offline".

The browser page reads through three commands from origin `viewer`:

- `blueprint.get` with `instrument` returns canonical saved blueprint JSON without opening it, plus `open_in_app`, which is true when open in the app. The page polls once per second.
- `panel.data` with `instrument` and `panel` returns resolved panel data after source transforms within the bounds below.
- `instrument.list` returns the list of saved instruments.

`panel.data` returns programs for a scene panel and control state when given a layout control id. `panel.data` bounds its payload sizes. A line above 8,192 points reduces to a min/max envelope of 2,048 buckets. Grids and images sample to at most 2,048 per side and 100,000 points. Histograms return bin counts, tables return at most 1,000 rows with text cells cut at 256 characters, and text panels return one value.

Each series line carries `name`, matching the app label. Columns use column names, while window or live sources use source names with `[row]` for matrix rows. Series data includes `x_name`.

A control answers `primitive: "control"` with `data` containing `id`, `kind`, `title`, `bind`, `value`, `text`, `enabled`, and `why`, plus `min`, `max`, and `choices` where defined. A toggle bound to `intervene:<point>` stays on during an active ablation and displays "ablate <point> · since step N".

A scene panel also includes `programs`, one entry per piece instance targeting that panel. Each entry holds `id`, `title`, `piece` (`name`, `version`, `from`), `state`, `error`, `instance`, `params`, and `resources`. In state `ready`, `instance` holds the wire `PROGRAM` fields: pin hash, manifest, `bind`, current `params`, panel, segments, `common`, `derive`, and `draw`. `resources` holds the newest kept version of each published resource at the session cursor as `{resource, step, count, stride, width, height, base64}`. Closed saved instruments receive no resources. Library, workspace, and inline pieces travel identically without exposing file paths. Foreign blueprint programs without a reviewed hash keep state `review` and error `program.needs_review` with no files, while missing or hash-mismatched pieces report `refused` with no files. One response holds at most 64 programs and 32 MiB of resources. The panel `version` tracks programs and resource updates, thus `known` still returns `unchanged` while idle.

Numeric arrays travel as `{"dtype": "f32" | "f64", "shape", "base64"}` using little-endian bytes in base64, while tables, cells, and counts travel as JSON. Passing a previous `version` as `known` returns `unchanged` with no payload until sources, blueprint, or catalog change. Thus the page polls once per second while the app resolves only changed panels.

```json
{"id":"api-12","ok":true,"result":{"bounds":[],"data":{"lines":[{"binding":"metrics.loss","count":200,"name":"loss","last":0.12,"row":null,"x":{"base64":"...","dtype":"f64","shape":[200]},"y":{"base64":"...","dtype":"f64","shape":[200]}}],"steps":200,"x_index":false,"x_name":"step"},"error":null,"panel":"curves","primitive":"series","state":null,"unchanged":false,"version":"3f2a9c0b5d17e640"}}
```

A panel with unreadable data answers with the resolver `error`, such as `resolve.unavailable` for an unattached live source. A panel with incompatible or empty data answers with `state` `mismatch` or `empty`.

### Page Snapshot

`page.snapshot` is the read of the instrument page whose drawing is the app's own blueprint runtime, compiled into the WebAssembly views. The browser session token and the viewer token run it, from origins `ui` and `viewer`. Agents do not see it, and the `agent` and `mcp` origins get `command.not_allowed`.

The answer has two parts, and each part has a version. The blueprint part holds the open blueprint and the workspace pieces that its programs pin, with each piece's `piece.toml` and files. The frame part holds the resolved data of every panel, field by field, and the values of the states and controls. It also holds each panel's last pick, the cursor and the kept steps, the published resources at the cursor, and the run's state and progress. It also holds what the app page's loading surfaces read: the state of the run that the page waits for, and the compile progress of the attached script's programs. The page sends the versions that it has as `known_blueprint` and `known_frame`, and the answer leaves out each part that did not change. With `cursor_step`, the frame is read at that step of the page's own held cursor, and the app's cursor does not move.

For a saved instrument that the app does not have open, `open_in_app` is false. The answer then has the same reach as `panel.data`: the saved blueprint, and the data of each panel from the saved blueprint without the session's values and kept steps. It has no values, picks, cursor, resources, run state or notices.

The app's frame thread compares the versions and resolves only the panels whose data changed. One thread of the app writes the answer as JSON, away from the frame thread and the hub's thread, and that thread reads the workspace pieces. It keeps one write in progress and one write in waiting for each browser session. A newer request of the same session replaces the waiting one, and the replaced request gets the newer answer.

## Threads and Limits

Requests that read or change app state wait for the app frame thread, which processes them between frames. These requests are instrument list, launch, capture, command execution, and approval lookups. The 5-second limit covers the wait before the frame thread accepts a command. After acceptance, the request waits for the command result, and requests held for approval wait as described under [`POST /v0/commands/{name}`](#post-v0commandsname).

| Limit | Value | Response Beyond Limit |
|---|---|---|
| Wait time for frame thread | 5 s | 504. A slow launch may still complete |
| Concurrent requests queued for frame thread | 8 | 503 with `Retry-After: 1` |
| Request header size | 16 KiB | 431 |
| Command body size | 1 MiB | 413 from header without body read |
| Command body arrival timeout | 10 s | 408 |
| Held commands (active, pending approval, or queued) | 32 | 503 with `Retry-After: 1` |
| Approval wait for `mcp` or `agent` command | 120 s | 200 with `command.approval_timeout` |
| Result wait for a held command | 600 s | 504. The command may still complete |
| Concurrent TCP connections, stream included | 512 | Connection closes |

Stream bounds match hub bounds ([Hub Setup](../python/stream-links.md#hub-setup)). When the app exits, pending requests receive 503.

## Errors

The HTTP interface answers errors with a JSON object `{"error": "<what went wrong>"}`.

| Status | Condition |
|---|---|
| 400 | Malformed instrument id or approval id. For a command: `X-Caliper-Origin` is not `viewer` with the viewer token, a checked header repeats, `Content-Length` is non-numeric, or body is not JSON. |
| 401 | Token is missing, wrong, or revoked. |
| 403 | `Host` or `Origin` header is refused, or the viewer token requests routes beyond the blueprint page, its three files, and its three commands. |
| 404 | Unknown endpoint or instrument (`app.instrument_not_found`), or a command endpoint in an app without a command layer. |
| 405 | Endpoint expects another method, named in `Allow`. |
| 408 | Command body did not arrive within 10 s of its headers. |
| 409 | The instrument cannot launch, or the workspace changed before command dispatch. |
| 411 | Command request lacked `Content-Length`. |
| 413 | Non-command request carried a body, or command body exceeded 1 MiB. |
| 415 | Command body did not use `application/json`. |
| 426 | `GET` on `/v3/stream` or `/v0/stream` was not a WebSocket upgrade. |
| 501 | Window capture on GL or Vulkan renderer, or command sent with `Transfer-Encoding`. |
| 503 | Frame thread queue full, 32 commands held, or app shutdown in progress. |
| 504 | Frame thread did not accept the request within 5 s, or held command returned no result within 600 s. |

## Worked Examples

These calls use your session token in `CALIPER_API_TOKEN` and run without review. With a [token file](#token-file), read the token from that file, for example `export CALIPER_API_TOKEN="$(head -n 1 api-token)"`.

```sh
export CALIPER_API_TOKEN=<the session token from the start line>
curl -H "Authorization: Bearer $CALIPER_API_TOKEN" http://127.0.0.1:7341/v0/info
curl -H "Authorization: Bearer $CALIPER_API_TOKEN" http://127.0.0.1:7341/v0/instruments
curl -X POST -H "Authorization: Bearer $CALIPER_API_TOKEN" http://127.0.0.1:7341/v0/instruments/com.example.my-viewer/launch
curl -o frame.png -H "Authorization: Bearer $CALIPER_API_TOKEN" http://127.0.0.1:7341/v0/capture.png
```

Command layer calls with your session token:

```sh
curl -H "Authorization: Bearer $CALIPER_API_TOKEN" http://127.0.0.1:7341/v0/commands
curl -X POST -H "Authorization: Bearer $CALIPER_API_TOKEN" -H "Content-Type: application/json" \
     -d '{"title": "Dashboard"}' http://127.0.0.1:7341/v0/commands/blueprint.new
curl -X POST -H "Authorization: Bearer $CALIPER_API_TOKEN" -H "Content-Type: application/json" \
     -d '{"overwrite": true}' http://127.0.0.1:7341/v0/commands/instrument.save
curl -H "Authorization: Bearer $CALIPER_API_TOKEN" http://127.0.0.1:7341/v0/approvals/ap-1
```

If the instrument already exists, the third call answers `command.needs_approval` with its approval id (`ap-1` here). The last call polls the decision.

An outside agent uses the token in `api.json`. The edit runs as `mcp` and waits for your review, thus the call returns after you decide:

```sh
AGENT_TOKEN=$(python3 -c 'import json, pathlib; print(json.loads((pathlib.Path.home() / "Library/Application Support/Caliper/api.json").read_text())["token"])')
curl -X POST -H "Authorization: Bearer $AGENT_TOKEN" -H "Content-Type: application/json" -H "X-Caliper-Group: turn-1" \
     -d '{"id": "note", "primitive": "text", "options": {"text": "Loss per step"}}' \
     http://127.0.0.1:7341/v0/commands/panel.create
```

In Python:

```python
import json, os, pathlib, urllib.request

api = json.loads((pathlib.Path.home() / "Library/Application Support/Caliper/api.json").read_text())
token = os.environ["CALIPER_API_TOKEN"]   # yours, from the start line; api["token"] would be reviewed as mcp
req = urllib.request.Request(api["url"] + "/instruments", headers={"Authorization": "Bearer " + token})
print(json.load(urllib.request.urlopen(req)))
```
