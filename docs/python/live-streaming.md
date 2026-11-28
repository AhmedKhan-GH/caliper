---
kind: concept
---

# Live Sessions

A PyTorch training script keeps full speed while Caliper shows its tensors live, because each view call avoids GPU waits and display waits. The `caliper` Python package opens a session automatically on the first view call and routes snapshots to every active viewer.

```mermaid
flowchart TB
    call(["caliper.show(t)"]) -->|tensor| ring["Snapshot Ring"]
    ring -->|local session| sess["Session Transport"]
    ring -->|own window| win["Window Transport"]
    ring -->|network stream| net["Network Sender"]
    sess -->|slot copy| shm[("Shared Memory")]
    win -->|completed snapshot| render["Render Thread"]
    net -->|WebSocket| hub["Hub or Browser View"]
    shm -->|reads| viewer["Caliper App or Viewer"]
    viewer -.->|heartbeat| shm
    viewer -->|apply| embed["Caliper Embed"]
    render -->|apply| embed
```

A snapshot travels from a view call to Caliper Embed through shared memory, an in-process render thread, or a loopback WebSocket stream.

## Sessions and Viewers

The training process acts as a producer. Its first `caliper.*` view call opens a local live session when no route is open yet, unless `CALIPER_SESSION=0` disables that automatic session. The session creates POSIX shared-memory segments and writes a session file in the `live/` folder of the data folder ([Folders and Environment](../reference/folders-and-environment.md)). The client updates that file when views change and removes it when the session closes. [Platform and Memory](../development/platform-and-memory.md#live-shared-memory-session-layout) describes the file, segments, and slots.

A viewer lists open sessions, attaches to one session, and writes a heartbeat on every poll. The producer performs one atomic load and one clock read to check whether a viewer watches the session. A heartbeat younger than 1 second indicates an attached viewer. When no viewer attaches, the view call returns immediately with no snapshot and no GPU work.

Viewers attach and detach freely while the script trains. Neither side waits for the other side. When a viewer detaches or crashes, its heartbeat clears or expires after 1 second. Snapshots then stop, training continues without interruption, and another viewer can attach.

### Session End

When the script closes the session, it marks the session closed, unlinks its shared-memory names, and removes the session file. The script does not wait for an attached viewer. If `SIGKILL` stops the script, the process cannot unlink its segments, and the viewer keeps the last frames with a session-ended banner. The next viewer that lists sessions detects the exited process ID, unlinks its stale segments, and removes its session file.

## Producer and Hub Flow

The `caliper` Python package supports two transport families from the same view calls. A local live session writes tensors into shared memory for the Caliper app or `caliper-viewer` on the same machine. A network stream sends reduced snapshots over a loopback WebSocket through `caliper.serve()` or `caliper.connect()`.

In a direct stream, `caliper.serve()` runs a loopback WebSocket server inside the training process. A Browser View, a notebook widget, the Caliper app, or `caliper-viewer` connects directly to that script. When the script exits, that server closes.

In a hub setup, `caliper serve` runs as a separate process that outlives individual scripts. Multiple training scripts call `caliper.connect()` and stream as producers into the hub. Viewers connect to the hub, list live and ended runs, and switch sessions without reconnecting. [Network Streaming](network-streaming.md) explains the wire transport and hub relay in detail.

## Snapshot

A local snapshot is one GPU-to-GPU copy into shared memory that the CPU can also read, queued on the same stream that PyTorch uses. The transport exposes each slot to PyTorch through DLPack. On MPS, the slot is a `kDLMetal` capsule for the segment's `MTLBuffer` at the slot offset. The snapshot runs as a queued `slot.copy_(src)` call.

Both processes map the segment as one shared-storage `MTLBuffer`. As a result, the tensor slot in the trainer and the draw source in the viewer share the same physical pages.

The GPU computes autoscale ranges with `torch.aminmax(src, out=...)` directly into the slot's metadata area. A points view also computes its bounding box on the device, and a histogram view bins values on the device. Caliper never calls `.item()`, `.cpu()`, or `synchronize()` on the hot path. Always pass device tensors such as `loss` directly to `caliper.series(loss, "loss")` instead of `loss.item()`, because `.item()` forces PyTorch to drain the GPU on every step.

An MPS tensor incurs no host copy at any stage. Caliper copies a CPU tensor once into shared pages, and it moves a tensor on another device to the CPU first.

### Slot Ring

Each view owns 3 slots, or 1 slot for a series. The producer writes a new snapshot only into an available slot. A slot is available when all three conditions hold:

- It is not the last published slot.
- The viewer does not hold a claim on it.
- No prior snapshot in that slot still waits for GPU completion.

When no slot is available, the producer drops the new snapshot and increments a drop counter. This rule guarantees that an in-flight snapshot finishes and publishes cleanly.

After the ring queues a snapshot, it records a `torch.mps.Event` and returns immediately. The ring publishes completed snapshots in order whenever `Event.query()` reports completion. Subsequent view calls poll those events, and a background publisher thread also polls every 2 ms while snapshots wait. Thus a snapshot taken before a long training step still reaches the viewer promptly.

Caliper never blocks on the viewer's GPU reads. The duration of a viewer slot claim depends on the view kind, as [Platform and Memory](../development/platform-and-memory.md#slot-claims) records.

## Sampling and Speed

Each view enforces a rate limit of 60 Hz by default. A call that arrives inside the rate interval returns after a single clock check. The viewer draws the newest completed snapshot of each view at up to 60 frames per second, and it skips older snapshots that completed between frames. A display cannot show more frames than its refresh rate, and every snapshot uses GPU time.

When a watched script calls `caliper.step()` and runs GPU derive programs, an adaptive cadence controller coordinates program passes and subscribed network views. That controller measures the base step time and the pass overhead, and it spaces passes across steps to keep overhead bounded ([Views in the Cadence](../agents/gpu-programs.md#views-in-the-cadence)). Every series value still arrives in chunks at each pass.

View calls apply no back-pressure and never wait for a slot, the GPU, or the viewer. In an unsynchronized GPU loop, PyTorch can queue work ahead of GPU execution. A snapshot then completes when the GPU reaches that point in its command queue. Latency grows with queue depth until the script reaches a natural sync point, such as logging or evaluation.

## Display Modes

The `caliper` Python package drives six display surfaces from one set of calls. Every surface shares the same view kinds, names, and snapshot semantics.

| Display Mode | Route | Process Model | Best Fit |
|---|---|---|---|
| Caliper app (`F4`) | Local session or WebSocket stream | Separate desktop process | Full Instruments, panels, and run control |
| `caliper-viewer` | Local session or WebSocket stream | Lightweight viewer process | Fast grid display and headless CI checks |
| `caliper.window()` | In-process Metal render thread | Same process as script | Quick standalone window during local runs |
| `caliper.offscreen()` | Synchronous offscreen canvas | Same process as script | Deterministic tests and pixel readback |
| Notebook widgets | Loopback WebSocket (`caliper.serve()`) | Browser inside JupyterLab or VS Code | Inline charts and controls inside notebooks |
| Browser View | Loopback WebSocket or `caliper serve` hub | Local browser tab | Multi-view grid and hub session switching |

The separate desktop Caliper app or `caliper-viewer` is the primary local mode. Because the viewer runs in its own process, the training loop cannot freeze the window or its input. The window keeps repainting during long training steps and keeps the last frames after the script stops or crashes. Conversely, a viewer hang never interrupts training.

`caliper.window()` opens a window inside the training process without a second binary. A background render thread repaints at 60 Hz, but AppKit delivers mouse, keyboard, resize, and close events only on the main thread. When the training loop runs on the main thread, window input waits unless you run training on a worker thread with `caliper.run(train)`. A process holds at most one in-process window, and closing or crashing the script closes that window.

`caliper.offscreen()` opens a synchronous offscreen canvas with no window. Every view call completes and renders before returning a `ShowStats` object, which makes readback tests deterministic. Notebook widgets (`caliper.widget()`) and the Browser View connect over `caliper.serve()` or a hub and update independently while Python executes.

## Limits

Local shared-memory sessions operate on macOS with Metal on Apple silicon only, with no Windows or Linux shared-memory path.

| Limit | Value |
|---|---|
| Platform | macOS with Metal on Apple silicon |
| Viewers per Local Session | 1 |
| Slots per View | 3, or 1 for a series |
| Default Rate Limit | 60 Hz |
| Verified Torch Version | 2.14.1 |
| Throughput Kept | 98.3 to 99.5 % in own window, 98.1 to 99.4 % in attach mode |

The throughput numbers compare 60 Hz live streaming against a commit-matched control on one machine ([Platform and Memory](../development/platform-and-memory.md#live-streaming)).

A local session accepts one viewer at a time because slot claims track one reader. Attach refuses a second viewer while a first viewer holds the session. Use `caliper.serve()` or `caliper serve` when multiple viewers must watch one run at once.

A points view holds its slot claim while the viewer draws that buffer. With 3 slots, a points ring fills more often than other kinds and updates near 50 times per second.

PyTorch does not formally document `torch.from_dlpack` on a foreign `kDLMetal` buffer. Caliper verifies this path on PyTorch 2.14.1, and `remove()` and `close()` wait for pending slot events before releasing any segment buffer.

Shape and layout checks run when Caliper builds a snapshot. An invalid tensor shape thus raises only when a viewer attaches. In `caliper.run()`, the worker thread cannot register signal handlers with `signal.signal`, and Ctrl-C arrives between Python bytecodes.

## Security

POSIX shared-memory segments and session files use mode `0600`, which restricts access to the same local user. A local live session opens no network socket.
