---
kind: concept
---

# Live Sessions

A PyTorch training script keeps full speed while Caliper shows its tensors live, because each view call avoids GPU waits and display waits. Caliper Py opens a session automatically on the first view call and routes snapshots to every active viewer.

```mermaid
flowchart TB
    call(["caliper.show(t)"]) -->|tensor| ring["Snapshot Ring"]
    ring -->|local session| sess["Session Transport"]
    ring -->|own window| win["Window Transport"]
    ring -->|network stream| net["Network Sender"]
    sess -->|slot copy| shm[("Shared Memory")]
    win -->|completed snapshot| render["Render Thread"]
    net -->|WebSocket| hub["Hub or Caliper Web"]
    shm -->|reads| viewer["Caliper App or Caliper Viewer"]
    viewer -.->|heartbeat| shm
    viewer -->|apply| embed["Caliper C++ View Part"]
    render -->|apply| embed
```

A snapshot travels from a view call to the Caliper C++ view part through shared memory, an in-process render thread, or a loopback WebSocket stream.

<video autoplay muted loop playsinline width="1600" height="900" style="width: 100%; height: auto;" poster="../../assets/animations/snapshot-ring.png" aria-label="Measured data flow across Python training, POSIX shared memory, and Caliper Viewer in the MNIST example">
  <source src="../../assets/animations/snapshot-ring.webm" type="video/webm">
  <source src="../../assets/animations/snapshot-ring.mp4" type="video/mp4">
</video>

The animation replays 85 ms of `python -m caliper.examples.mnist --mode attach` on an Apple M5 Max at 1/200 speed. A headless Caliper Viewer attaches to the live session and writes heartbeats to `/session-ctl`. The recorder (`docs/assets/animations/snapshot-ring/record.py`) logs each `caliper.show` call on `conv1.filters`, each GPU copy, each publish, and each viewer read. Bronze highlights producer work and slot writes, while teal marks a viewer-claimed slot and the active viewer frame. Inside the 85 ms window across steps 459 to 482, the 60 Hz rate limit skips 19 of 24 calls. The producer publishes 5 snapshots across all 3 slots, and the viewer reads 4 while a newer publish replaces `seq 100`.

Across all 900 steps in 3.40 s, the rate limit skips 716 calls and 184 calls write into a free slot. Each snapshot waits a median of 2.80 ms from its call to its publish, and the drop counter stays at 0. The viewer reads 159 snapshots at 49.3 frames per second through zero-copy Metal imports with 0 copies. A newer snapshot replaces the other 25 snapshots before the viewer polls them, and all four mini-views show recorded tensors.

## Sessions and Viewers

The training process acts as a producer. Its first `caliper.*` view call opens a local live session when no route is open yet, unless `CALIPER_SESSION=0` disables that automatic session. The session creates POSIX shared-memory segments and writes a session file in the `live/` folder of the data folder ([Folders and Environment](../reference/folders-and-environment.md)). The client updates that file when views change and removes it when the session closes. [Platform and Memory](../development/platform-and-memory.md#live-shared-memory-session-layout) describes the file, segments, and slots.

A viewer lists open sessions, attaches to one session, and writes a heartbeat on every poll. The producer performs one atomic load and one clock read to check whether a viewer watches the session. A heartbeat younger than 1 second requests snapshots. On Linux, the reader lock controls admission. When no viewer attaches, the view call returns immediately with no snapshot and no GPU work.

Viewers attach and detach freely while the script trains. Neither side waits for the other side. When a viewer detaches or crashes, its heartbeat clears or expires after 1 second. Snapshots then stop and training continues. On Linux, the next viewer can attach after the last pending CUDA read releases its claim and the reader lock.

### Session End

When the script closes the session, it marks the session closed, unlinks its shared-memory names, and removes the session file. The script does not wait for an attached viewer. If `SIGKILL` stops the script, the process cannot unlink its segments, and the viewer keeps the last frames with a session-ended banner. The next viewer with access to the same shared memory checks ownership before it removes stale segments and the session file. On Linux, it checks the producer lock. On macOS, it checks the process identity.

## Producer and Hub Flow

Caliper Py supports two transport families from the same view calls. A local live session writes tensors into shared memory for Caliper App or Caliper Viewer (`caliper-viewer`) on the same machine. A network stream sends reduced snapshots over a loopback WebSocket through `caliper.serve()` or `caliper.connect()`.

In a direct stream, `caliper.serve()` runs a loopback WebSocket server inside the training process. Caliper JS, a notebook widget, Caliper App, or Caliper Viewer connects directly to that script. When the script exits, that server closes.

In a hub setup, `caliper serve` runs as a separate process that outlives individual scripts. Multiple training scripts call `caliper.connect()` and stream as producers into the hub. Viewers connect to the hub, list live and ended runs, and switch sessions without reconnecting. [Network Streaming](network-streaming.md) explains the wire transport and hub relay in detail.

## Snapshot

A local snapshot is one GPU-to-GPU copy into shared memory that the CPU can also read, queued on the same stream that PyTorch uses. The transport exposes each slot to PyTorch through DLPack. On MPS, the slot is a `kDLMetal` capsule for the segment's `MTLBuffer` at the slot offset. The snapshot runs as a queued `slot.copy_(src)` call.

Both processes map the segment as one shared-storage `MTLBuffer`. As a result, the tensor slot in the trainer and the draw source in the viewer share the same physical pages.

The GPU computes autoscale ranges with `torch.aminmax(src, out=...)` directly into the slot's metadata area. A points view also computes its bounding box on the device, and a histogram view bins values on the device. Caliper never calls `.item()`, `.cpu()`, or `synchronize()` on the hot path. Always pass device tensors such as `loss` directly to `caliper.series(loss, "loss")` instead of `loss.item()`, because `.item()` forces PyTorch to drain the GPU on every step.

An MPS tensor incurs no host copy at any stage. On Linux, a CUDA device with both pageable-memory attributes can write directly to the shared pages. PyTorch sees each slot as a DLPack `kDLCUDA` tensor. The writer uses `copy_` on the current CUDA stream to preserve the order of the model operations. It publishes the slot after the CUDA event completes. Series values use the CPU. Caliper copies a CPU tensor once into shared pages, and it moves a tensor on another device to the CPU first.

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

Caliper Py drives six display surfaces from one set of calls. Every surface shares the same view kinds, names, and snapshot semantics.

| Display Mode | Route | Process Model | Best Fit |
|---|---|---|---|
| Caliper App (**Attach Session**) | Local session or WebSocket stream | Separate desktop process | Full Instruments, panels, and run control |
| Caliper Viewer (`caliper-viewer`) | Local session or WebSocket stream | Lightweight viewer process | Fast grid display and headless CI checks |
| `caliper.window()` | In-process Metal render thread | Same process as script | Quick standalone window during local runs |
| `caliper.offscreen()` | Synchronous offscreen canvas | Same process as script | Deterministic tests and pixel readback |
| Notebook widgets | Loopback WebSocket (`caliper.serve()`) | Browser inside JupyterLab or VS Code | Inline charts and controls inside notebooks |
| Caliper Web | Loopback WebSocket or `caliper serve` hub | Local browser tab | Multi-view grid and hub session switching |

Caliper App or Caliper Viewer is the primary local mode. Because the viewer runs in its own process, the training loop cannot freeze the window or its input. The window still repaints during long training steps and keeps the last frames after the script stops or crashes. Conversely, a viewer hang never interrupts training.

`caliper.window()` opens a window inside the training process without a second binary. A background render thread repaints at 60 Hz, but AppKit delivers mouse, keyboard, resize, and close events only on the main thread. When the training loop runs on the main thread, window input waits unless you run training on a worker thread with `caliper.run(train)`. A process holds at most one in-process window, and closing or crashing the script closes that window.

`caliper.offscreen()` opens a synchronous offscreen canvas with no window. Every view call completes and renders before it returns a `ShowStats` object, which makes readback tests deterministic. Notebook widgets (`caliper.widget()`) and Caliper JS connect over `caliper.serve()` or a hub and update independently while Python executes.

## Limits

Local shared-memory sessions operate on macOS with Metal on Apple silicon. On Linux, Caliper Py can produce a local session, and a CUDA device that reports both pageable-memory attributes writes its slots without a host copy. A local viewer for Linux is not available yet. Windows has no shared-memory path.

| Limit | Value |
|---|---|
| Platform | macOS with Metal on Apple silicon. Linux for the Caliper Py producer |
| Viewers per Local Session | 1 |
| Slots per View | 3, or 1 for a series |
| Default Rate Limit | 60 Hz |
| Verified Torch Version | 2.14.1 |
| Throughput Kept | 98.3 to 99.5 % in own window, 98.1 to 99.4 % in attach mode |

The throughput numbers compare 60 Hz live streaming against a commit-matched control on one machine ([Platform and Memory](../development/platform-and-memory.md#live-streaming)).

A local session accepts one viewer at a time because slot claims track one reader. Attach refuses a second viewer while a first viewer holds the session. Use `caliper.serve()` or `caliper serve` when multiple viewers must watch one run at once.

A heatmap, image or points view holds the claim on the slot that it shows. A points view also holds the slot before it while the viewer still draws that buffer. With 3 slots, a points ring fills more often than other kinds and updates near 50 times per second.

PyTorch does not formally document `torch.from_dlpack` on a foreign `kDLMetal` buffer. Caliper verifies this path on PyTorch 2.14.1, and `remove()` and `close()` wait for pending slot events before releasing any segment buffer.

Shape and layout checks run when Caliper builds a snapshot. An invalid tensor shape thus raises only when a viewer attaches. In `caliper.run()`, the worker thread cannot register signal handlers with `signal.signal`, and Ctrl-C arrives between Python bytecodes.

## Security

POSIX shared-memory segments and session files use mode `0600`, which restricts access to the same local user. A local live session opens no network socket.
