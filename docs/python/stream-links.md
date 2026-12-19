---
kind: procedure
---

# Network Streams

A script streams live views over a loopback WebSocket directly with `caliper.serve()` or routes multiple runs through a persistent `caliper serve` hub with `caliper.connect()`. Caliper Py setup lives in [Installation](../introduction/installation.md), and the network transport design lives in [Network Streaming](network-streaming.md).

```mermaid
sequenceDiagram
    participant S as Script
    participant F as Stream or Hub File
    participant V as Viewer
    S->>F: register stream link
    V->>F: read file or pasted link
    V->>S: connect with token
    S-->>V: views and snapshots
    S->>F: remove file at close
```

Viewers attach to a single script or a hub with the same Caliper Net links and command-line flags.

## Single-Script Server

Start an embedded loopback server inside any training script or notebook with `caliper.serve()`:

```python
import caliper

server = caliper.serve()
```

The server binds to `127.0.0.1` on an available port (or a specific `port=`), generates a random session token, and prints the Caliper Web link `http://127.0.0.1:<port>/?token=<token>`. Pass `control=False` to serve views read-only. Call `server.close()` or `caliper.close()` at shutdown.

### Stream Listing

The server writes one JSON file with mode `0600` in `streams/` under the [Caliper data directory](../reference/folders-and-environment.md). Only the owner can access this folder (mode `0700`). On Linux, the file name includes the session ID. Other platforms use `<pid>.json`. The server removes the file on close.

The **Sessions** list in Caliper App reads `streams/` and displays each active stream with state `stream`. Caliper Viewer (`caliper-viewer`) does not list stream files. The app accepts a stream file only when all four checks pass:

- The file belongs to the same user with no group or world read bits.
- The hostname matches the name of this computer. On Linux, the boot ID and the network namespace must also match.
- On Linux, the server holds the file lock. On macOS, the process ID and start time identify a live process.
- The link targets `127.0.0.1` on the recorded port.

The app removes stale files when it lists streams. Linux readers skip version 1 records because these records have no lock. To attach to an older server, use its stream link.

### Link Forms

Attach to a stream from another data directory or a hub with the printed link. Caliper App and Caliper Viewer accept both forms, and `localhost` can replace `127.0.0.1`:

- **Caliper Web link:** `http://127.0.0.1:<port>/?token=<token>`
- **WebSocket stream link:** `ws://127.0.0.1:<port>/v3/stream?token=<token>`

When a hub holds multiple sessions, append `&session=<session id>` to select one run. When a hub holds one live session, viewers attach to it automatically.

### Stream Attachment

1. In Caliper App, click **Attach Session**, select a listed stream row, and press Enter. Or paste a link below the session list and click `Attach link`.
2. To open Caliper App directly on a stream, pass `--url`:

```sh
caliper --url "ws://127.0.0.1:8765/v3/stream?token=$TOKEN"
```

3. To attach Caliper Viewer (`caliper-viewer`) or run a headless CI check, pass `--url`:

```sh
caliper-viewer --headless --url "ws://127.0.0.1:8765/v3/stream?token=$TOKEN" --exit-after 5 --stats
```

On macOS, use a private pipe with `--url -` to keep the app's link out of process arguments. See [SSH Stream Attachment](../reference/cli.md#ssh-stream-attachment) for the command.

The viewer subscribes to every view with its default data view. If the script stops or the connection drops, views keep their last rendered pixels and display a session-ended status.

## Desktop MNIST Demo Over SSH

Caliper App on the Mac displays the bundled MNIST project. The NVIDIA DGX Spark trains the model on CUDA and uses Vulkan for GPU programs. The same GPU must support both. The instruments can request results from the model after the last training step.

Use the same Caliper version on both computers. Install Caliper App and the **caliper Command** on the Mac. See [First-Launch Setup](../introduction/installation.md#first-launch-setup). On the Spark, install the [Linux CUDA producer](../introduction/installation.md#linux-cuda-producer) without `--demos mnist`. The producer wheel must include `caliper._producer`.

Start the producer in a private terminal on the Spark. The run directory holds the checkpoints and stream link. Keep the link and the terminal output private.

```sh
(
  umask 077
  run=$(mktemp -d) || exit
  printf 'Run directory %s\n' "$run"
  export CALIPER_RUN_DIR="$run" CALIPER_RUN_ID=mnist CALIPER_RUN_LINK_FILE="$run/link.txt"
  "$HOME/.local/caliper-producer/share/caliper/venv/bin/python" -I -m caliper.examples.mnist \
    --mode app --device cuda --lr 0.1 --probe-every 2 --steps 400 --seed 1 --pace 0.12
)
```

Keep the producer terminal open. Find the port in the private HTTP link after `or open`. On the Mac, replace both instances of `8765` with that port. Replace `ssh.example.invalid` with your SSH host. Keep the tunnel open.

```sh
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8765:127.0.0.1:8765 ssh.example.invalid
```

In another Mac terminal, enter this block in zsh or Bash. Paste the full HTTP link at the hidden prompt.

```sh
(
  set +ax
  unset stream_link
  printf 'Stream link: '
  IFS= read -rs stream_link || exit
  printf '\n'
  builtin printf '%s\n' "$stream_link" | caliper --url -
)
```

On the Live page, select **Open MNIST Demo**. The button appears when the stream supplies the three Class Separation probes and permits evaluation and GPU programs. The app opens Class Separation without a local trainer. Use **Pause** and **Resume** to control the Spark. For a single step, pause the run and return to Home. Click **Live Page**, use **Step**, then select **Open MNIST Demo** again.

Select **Home**, then **Projects**. While the run is active, **Current Run** shows the remote status, checkpoint, and available batch metrics. Select **Reopen Instrument** or **Reopen Workspace** to return to the same instrument.

Use the [MNIST instrument tabs](../examples/mnist.md#built-in-demo) to inspect the remote model. For example, select **Decision Boundary**. Change **Blend alpha** to request class scores for a different input. The Spark evaluates the input, and Caliper App shows the reply.

The producer holds the model at step 400 for further evaluation. Close the app, then press Control-C in the producer and tunnel terminals. Remove the private run directory when you no longer need its checkpoints.

## Hub Setup

The `caliper serve` command runs a standalone hub that holds sessions for multiple scripts at one address and outlives individual training runs ([Shot and Serve Commands](../reference/shot-and-serve-commands.md#caliper-serve)). Use a hub when several scripts stream concurrently, when a notebook kernel restarts often, or when you inspect runs after scripts exit.

```mermaid
flowchart LR
    s1["Script A"] -->|producer stream| hub["Hub"]
    s2["Script B"] -->|producer stream| hub
    hub -->|session list and views| v["Viewer"]
```

### Hub Startup

Start the hub on loopback port `7340` (or pass `--port <n>`, with `--port 0` for any free port):

```sh
caliper serve
```

To keep one viewer URL across hub restarts, store the token in a mode `0600` file. Pass that file with `--token-file` instead of putting the secret in process arguments:

```sh
python3 -c "import secrets; print(secrets.token_urlsafe(24))" > ~/.caliper-hub-token
chmod 600 ~/.caliper-hub-token
caliper serve --token-file ~/.caliper-hub-token
```

To serve the Caliper Web page from the hub, pass `--assets` with the `_web` folder inside Caliper Py:

```sh
caliper serve --assets "$(python3 -c 'import caliper, os; print(os.path.join(os.path.dirname(caliper.__file__), "_web"))')"
```

At startup, the hub writes a mode `0600` hub file (`hub.json` in the app-data folder, or `$CALIPER_HUB_FILE`) holding its address and token. Press `Ctrl-C` or send `SIGTERM` to shut the hub down cleanly and remove the hub file while connected scripts continue training.

### Producer Connection

In Python, call `caliper.connect()` to stream a script into the running hub:

```python
import caliper

hub = caliper.connect()
```

Without an argument, `caliper.connect()` reads `CALIPER_HUB_URL` and then the hub file. You can also pass the hub's viewer or stream URL explicitly. The call returns immediately and connects on a background thread through `caliper._netio` ([Native Modules](native-modules.md)). A script can run both `caliper.serve()` and `caliper.connect()` at once.

If the hub restarts or drops the socket, the native sender reconnects with backoff from 0.5 seconds up to 30 seconds. It resumes its session using the same session ID, PID, and start time. If another script proposes an active ID, the hub appends `-2`, `-3`, and so on. If a new script proposes the ID of an ended session, the hub replaces the ended session and moves attached viewers to the new run.

### Retained Sessions and State

When a producer disconnects, its session stays listed with state `ended` for 24 hours (up to 32 ended sessions). Late viewers receive retained series curves (up to `1,048,576` values per series) and the latest snapshot of each watched data view (up to 64 idle data views). The hub also keeps the latest scene state, controls, and selections. An unwatched data view cannot compute after exit, so the hub returns the last watched data view or `unknown_view`.

All retained hub state shares a default budget of 2 percent of physical RAM with a 1 GiB floor (`CALIPER_HUB_RETAINED_BYTES` overrides it). Over budget, the hub evicts oldest ended sessions first, then least-recently-used idle data views, then cached scene states. If live sessions fill the budget, series stop growth and keep at least 4,096 newest values per view. Memory-pressure warnings from the OS also evict ended sessions and unwatched idle snapshots.

### Controls and Selections

Hub control forwarding is disabled by default. Without `--allow-control`, the hub advertises read-only controls in `WELCOME` and answers every `CONTROL` message with `forbidden`. Start the hub with `--allow-control` to enable pause, step, parameters, actions, and interventions through the hub:

```sh
caliper serve --allow-control
```

The hub rewrites request IDs per viewer and routes every `CONTROL_REPLY` back to the caller. It answers locally with `not_attached`, `unsupported` (ended or non-control session), or `timeout` (1 minute for controls, 10 minutes for actions). It returns `limit` past 64 waiting requests per viewer or 1,024 per session.

Linked selections need no extra flag because selecting does not mutate training state. Viewer select events reach the script and broadcast to every `selection`-capable viewer with or without `--allow-control`.

### Resource Limits

| Limit | Value | Beyond Limit |
|---|---|---|
| Viewer connections | 256 | `ERROR limit`, close code 4005 |
| Live producer sessions | 64 | `ERROR limit`, close code 4005 |
| Total TCP connections | 512 | Immediate close |
| Subscriptions per viewer or script | 256 | `VIEW_REPLY limit` |
| Ended sessions | 32 (24 hours each) | Oldest evicted |
| Idle data views per session | 64 | Least recently used evicted |
| Retained series values per view | 1,048,576 | Oldest values dropped |
| Total retained hub memory | 2 percent of physical RAM, 1 GiB floor (`CALIPER_HUB_RETAINED_BYTES`) | Eviction order above |
| Item spaces kept per session | 16 | Extra spaces dropped |
| Waiting controls per viewer / session | 64 / 1,024 | `CONTROL_REPLY limit` |
| Send queue per connection | 0.5 percent of physical RAM, 160 MiB floor (`CALIPER_HUB_QUEUE_BYTES`) | Backpressure on data and state, close code 1008 on request floods |

Slow viewers do not disconnect with close code 1008 when producer data or state exceeds socket throughput. Snapshots, scene batches, resources, controls, selections, view lists, program states, and session lists coalesce or wait until the socket drains. Series subscriptions advance from retained rings. When a producer send queue fills, the hub returns a limit error to the viewer instead of a producer disconnect. Close code 1008 applies only when a peer floods inbound requests or pings and does not read replies.

### Wire Protocol 3.3 Backpressure

Caliper Net wire protocol 3.2 handles backpressure locally through socket drain waits, latest-wins state updates, and retained rings. Wire-level flow control requires a new protocol minor version and stays deferred to Caliper Net wire protocol 3.3:

- Receiver-granted flow-control credits per subscription that let a viewer pace multi-frame bundles before transmission.
- Loss-free producer pause handshakes when a slow subscriber falls behind the retained series or text ring capacity.
- Explicit wire status notifications that report subscription rate limits and coalesced frame counts to the viewer interface.

## Troubleshooting and Security

| Symptom | Cause | Remedy |
|---|---|---|
| The Event Log says refused, nothing listens | No server binds that port | Verify the port in the printed link |
| The Event Log says refused, HTTP 403 | Token mismatch | Copy the current link from the script or hub |
| `caliper-viewer` exits with status 2 | Connection or session attach failed | Verify URL, token, and `&session=` value |
| Link rejected | Host is not `127.0.0.1` or `localhost` | Use a loopback address |
| `caliper.connect()` raises `RuntimeError` | Missing hub file or missing `caliper._netio` | Start `caliper serve` and check [Setup and Build](../development/setup-and-build.md) |

Every server and hub listens only on `127.0.0.1`, verifies `Host` and `Origin` headers, and requires the session token on WebSocket upgrades. Treat links carrying `--allow-control` tokens as private secrets. Any local client with that token can pause connected scripts, change registered parameters, and trigger registered actions.
