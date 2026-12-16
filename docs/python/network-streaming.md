---
kind: concept
---

# Network Streaming

Network streaming sends live views over a loopback WebSocket while the script trains at full speed. Viewers include notebook widgets, Caliper JS, Caliper App, and the hub.

```mermaid
flowchart LR
    train["Training Thread"] -->|reduced copy| pump["Pump"]
    pump -->|completed snapshot| sender["Native Sender"]
    sender -->|WebSocket messages| viewer["Viewer"]
    sender -->|WebSocket messages| hub["Hub"]
    hub -->|WebSocket messages| viewer
    viewer -->|requests and events| sender
```

A reduced snapshot travels from the training thread through the pump and the native sender to each subscribed viewer, either directly or through a hub.

## Components

| Component | Role |
|---|---|
| Producer | The Python process that calls live views, such as a training script or notebook kernel. `caliper.serve()` starts its loopback server. |
| Viewer | Any client that reads the stream and draws views, such as Caliper JS, a notebook widget, Caliper Viewer (`caliper-viewer`), or Caliper App. |
| Hub | The `caliper serve` process that relays multiple producers to multiple viewers. |
| Training Thread | The thread in the producer that executes model steps and calls `caliper` view functions. |
| Pump | The `caliper.net` Python thread that polls GPU copy events and hands completed bytes to the sender. |
| Native Sender | The `caliper._netio` C++ module that serves browser assets and sends wire frames without the GIL. |

Multiple producers can stream to one hub, and multiple viewers can watch that hub simultaneously. The hub outlives individual scripts and keeps each ended session inspectable. Any viewer built for `caliper.serve()` connects to a hub unchanged ([Roles and Terms](../reference/wire-protocol.md#roles-and-terms)). [Caliper Net](../reference/wire-protocol.md) defines every version 3 message on the wire.

## Calls and Transports

A script calls `show()`, `points()`, `series()`, `histogram()`, `scene()`, and `watch()` once, regardless of which viewers attach. Every open route inspects each call, and every route with an attached viewer takes its own snapshot. Local sessions write to shared memory and in-process windows use a local render thread ([Live Sessions](live-streaming.md)). The network route sends copies over a loopback WebSocket.

View names, arguments, and rate limits stay the same across routes. On a system with all three viewers, the same training script can display in Caliper App, a notebook widget, and Caliper JS at the same time.

Local transports share physical tensor pages with zero copies ([Zero-Copy Tensors](zero-copy-tensors.md)). The network route uses host memory to encode each snapshot as a binary wire frame.

In a browser, each `<caliper-view>` element selects its renderer per view ([Renderer Selection](../web/browser-elements.md#renderer-selection)). When WebGPU provides an adapter and the WebAssembly views are installed, Caliper's compiled views draw heatmaps, images, points, series, histograms, and scenes on the GPU. Otherwise, TypeScript views draw with Canvas 2D. Both paths share selection, picking, and hover gestures in source coordinates, so `widget.selection` and `server.events()` never depend on the browser renderer.

## Device-Side Reduction

Training tensors can exceed what a viewer needs to draw. Under the default budget, a heatmap pools to at most 512 by 512 values, or 1 MiB ([Data Views](data-views.md)). For MPS, the network route reduces tensors on the device before it copies each snapshot into pinned host memory. For CUDA, `python/caliper/_convert.py` detaches tensors and copies them to the CPU before data views and wire encoding. It also copies same-device point labels to the CPU before wire encoding.

The producer computes tensor reductions. See the MPS measurements in [Platform and Memory](../development/platform-and-memory.md#live-streaming).

## Latest-Wins Delivery

Each snapshot carries the newest state of one view together with a sequence number. The sender delivers one data frame at a time per connection and keeps at most one pending snapshot per subscription. When a newer snapshot arrives before the previous one leaves, the newer snapshot replaces the pending one. A slow viewer receives fewer frames rather than stale frames, and producer memory stays bounded.

Producer state updates for controls, selections, view lists, program states, and session lists also coalesce in place while a slow socket drains. Slow viewers thus stay connected instead of a disconnect with close code 1008.

Series views form the one exception because loss curves require every point. A series message transmits a delta with its starting absolute index and all new values appended after the previous send. The sender coalesces unsent values into one pending chunk and never drops them.

The producer retains the newest 1,048,576 values per series whether or not a viewer subscribes, exceeding the protocol minimum of 4,096. A viewer that joins late receives that retained history first and then continues with live deltas. Because every delta carries an absolute index, a late viewer draws the exact same curve.

The producer sends snapshots only for views with active subscriptions. For a named CUDA view, offer registration or refresh can copy tensors to the CPU before the producer checks for a subscription.

## Non-Blocking Training

An MPS view call queues device-side reduction and a non-blocking copy into pinned host memory. A CUDA view call can wait for the copy to the CPU. Encoding and socket I/O run outside the training thread. A slow viewer or a disconnect never blocks training. Pass `loss.detach()` or `loss` directly to avoid the GPU synchronization in `loss.item()`.

To minimize GIL contention, `caliper._netio` moves HTTP serving, framing, coalescing, and socket sends onto a C++ thread ([Native Modules](native-modules.md)). Due views snapshot together on a shared tick. When a watched script calls `caliper.step()` with GPU programs active, the adaptive cadence controller sets those ticks. Fast loops typically tick a few times per second while every series value arrives in batches ([Views in the Cadence](../agents/gpu-programs.md#views-in-the-cadence)). Scripts without `caliper.step()` tick on the clock at up to 60 Hz.

Individual view rates and viewer `max_rate` settings throttle subscriptions down without raising the tick rate. When `caliper._netio` is absent or `CALIPER_NETIO=0` is set, `caliper.serve()` falls back to a pure-Python `websockets` sender on an `asyncio` thread and logs a one-time notice. Measured overhead for both senders appears in [Platform and Memory](../development/platform-and-memory.md#live-streaming).

## Remote CUDA Streams

A training script on a remote Linux machine with CUDA or NVIDIA GB10 streams to macOS over an SSH tunnel. Start `caliper.serve()` inside the remote training script, or start `caliper serve` on that machine and call `caliper.connect()`. Both modes bind only to `127.0.0.1` and print a private HTTP URL with a session token. Because traffic travels over SSH to local loopback, the remote server never exposes a public network port.

```sh
ssh -L <port>:127.0.0.1:<port> <user>@<host>
```

Run that SSH command on your local machine to forward the remote loopback port to `127.0.0.1:<port>`. On macOS, attach Caliper App with `caliper --url <http-url>`, or paste the URL into **Sessions** in Caliper App. You can also open the same `http://127.0.0.1:<port>/?token=<token>` URL directly in Caliper Web. Keep the token private and out of shared logs because any local client with that URL can access the stream.

Caliper App shows the round-trip time of the stream connection in its status bar. The measurement includes application and SSH tunnel time. See [Session Timing](viewer.md#session-timing).

## Limits

Network streaming delivers reduced snapshots over loopback on one machine or through SSH port forwarding with the following bounds.

| Limit | Value |
|---|---|
| Platform | macOS and the Linux aarch64 training build |
| Machine | The server binds to `127.0.0.1`. Remote viewers connect through SSH port forwarding. |
| Copies | MPS copies after device-side reduction. CUDA copies to the CPU for snapshot preparation. |
| Browser Work | Browsers draw snapshots and run no model code or library Instruments. |
| WebAssembly Heap | 32-bit WebAssembly caps the view module heap at 512 MiB, bounding snapshot sizes. |
| Browser Copy | Browsers copy snapshots from WebAssembly memory into the browser GPU process. |
| Canvas Input | Pointer, wheel, keyboard, and text reach a focused canvas, but clipboard, multi-touch, and screen readers do not. |
| Browsers | Headless Chromium is tested on SwiftShader and Apple GPU at DPR 1 and 2. Without WebGPU, Canvas 2D renders. |
| Widget Traits | Notebook `selection` and `data_view` traits sync over Jupyter messages between cells, while widget pickers work live over the stream. |
| Stream Order | One WebSocket delivers frames in order, so a large snapshot delays frames behind it. |
| Queued Requests | The native sender queues at most 256 viewer requests per connection and closes peers that flood unread replies with code 1008. |
| Throughput Kept (MPS Measurement) | 95.4 to 99.0 % of a commit-matched control with one or two viewers ([Platform and Memory](../development/platform-and-memory.md#live-streaming)). |

## Security

The server binds exclusively to `127.0.0.1`, restricting connections to local processes. Each start generates a random session token that the WebSocket stream requires. Static viewer assets contain no run data and serve without the token, and the page reads its token from its own URL.

Treat the printed stream link like a password because any local client with that token can read views while the server runs. The server validates the `Host` header on HTTP requests and the `Origin` header on WebSocket upgrades, blocking cross-site requests and DNS rebinding from unrelated browser tabs.

The stream carries only view data, subscriptions, data-view requests, viewer events (`select`, `pick`, `hover`), and permitted run controls. It never executes arbitrary viewer code and never carries host shell commands. Traffic stays unencrypted because sockets never leave loopback.
