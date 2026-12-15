---
kind: concept
---

# Live Sessions

A C++ program opens transports explicitly on a `caliper::Session` or on the process default session.

```mermaid
flowchart TD
    call["Session::show() or series()"] --> router["Session Router"]
    router -->|open_local| shm[("POSIX Shared Memory (macOS and Linux)")]
    router -->|serve or connect| net["Network Sender (WebSocket 3.2)"]
    shm -->|Linux| reader["Headless Session Reader"]
    shm -->|macOS| viewer["Caliper App or Caliper Viewer"]
    net -->|binary frames| remote["Caliper Web, Caliper App, or Hub"]
    shm -->|macOS attach_session| emb["caliper::embed::Core"]
    net -->|attach_url| emb
```

One set of view calls feeds both the local shared-memory route and the network WebSocket route at the same time.

## Session Ownership

Every C++ call runs on a `caliper::Session` instance. For simple binaries, free functions in `namespace caliper` such as `caliper::show()` and `caliper::step()` forward to `caliper::default_session()`.

Create explicit `caliper::Session` objects when one process runs multiple isolated experiments or unit tests. Each `Session` owns its own views, scenes, parameters, actions, local shared-memory segments, and network sender. `Session` is move-only, and its destructor calls `close()` to stop background threads and remove session files cleanly.

## Local Shared Memory

A call to `session.open_local()` creates POSIX shared-memory segments on macOS and Linux. The sender needs no graphics framework. The session writes a discovery file in the `live/` folder of the Caliper data directory unless `LocalOptions::write_session_file` is `false` ([Folders and Environment](../reference/folders-and-environment.md)).

On macOS, Caliper App, Caliper Viewer (`caliper-viewer`), and `caliper::embed::Core::attach_session()` read that control segment and map each view segment by name. Both sides follow the shared-memory layout in [Platform and Memory](../development/platform-and-memory.md#live-shared-memory-session-layout). On Linux, a headless reader can use the same protocol. For example, `mnist_train --mode attach --device cpu` waits for a local reader. It does not start a viewer. The trainer also starts a network server for run controls.

### Viewer Attachment and Heartbeats

An attached viewer writes a timestamp heartbeat into the shared control block on every poll. `Session::attached()` counts an open local session as one attached viewer when that heartbeat stays within 1 second. It then adds any attached WebSocket viewers.

Use `Session::local_attached()` to check only the local heartbeat. On Linux, one reader holds a lock on the session until it releases its last claim and disconnects. The kernel releases the lock when the reader exits, and another reader can then attach. A heartbeat timeout cannot release a slot that a GPU can still read. On macOS, when a viewer detaches or exits, its heartbeat expires after 1 second and another viewer can attach.

The calls `close_local()` and `close()` mark the session closed, unlink its segments and remove the discovery file. Existing reader mappings stay valid. Neither call waits for the GPU. A view call that is in progress during `close_local()`, `open_local()`, `remove()` or a new `offer()` of its view publishes nothing after that call. Its data does not go to the new session or to the new view.

## Latest-Wins Rings

Each local heatmap, image, point cloud, or histogram allocates a 3-slot ring in its shared-memory segment. A series allocates 1 slot with a ring buffer of `kSeriesLocalCapacity` (`4096`) floats.

When a view call writes a local snapshot, the client selects a slot that is free under these checks:

- The slot is not the last published slot.
- No unfinished write occupies the slot.
- The viewer does not hold an active read claim on the slot.
- The viewer does not hold a previous-frame claim on the slot.

If every slot is busy, the client increments its drop counter and returns immediately. As a result, a slow viewer drops intermediate frames and never stalls the producer loop.

For [Linux CUDA snapshots](zero-copy-tensors.md#linux-cuda-snapshots), the sender reserves the slot before it starts GPU work. When no slot is free, the call starts no GPU work and keeps no data. The sender then records an event on the caller stream after the writes. It keeps the source tensor and its device copy until the event completes.

A separate thread polls the events and never waits for one. For each view, it publishes the newest completed snapshot and gives back the slots of older ones. A snapshot of one view does not wait for another view. In one view, a snapshot waits for the earlier snapshots of that view. The last snapshot needs no further call. Removal, replacement and close prevent publication from the old segment. The sender keeps the mapping until the GPU finishes.

When a write fails after its first GPU operation, the view call throws. The sender gives the slot back after the GPU completes that work, and it never publishes the slot. If no query can prove completion, the sender retains the slot until process exit. Only the destructor of the session waits for GPU work that is still in progress.

## Rate Limits and Non-Wait Behavior

Every view enforces a default rate limit of `kDefaultRateHz` (`60.0` Hz). A call that arrives inside the interval returns `false` after one monotonic clock check with no tensor copy or conversion. Set `rate_hz` to `0.0` to snapshot on every call when a slot is free, or set a positive frequency to throttle one view.

A series call records every value on open transports and uses `rate_hz` only to pace local shared-memory publication. For views registered with `offer()`, `update_source()` and `trigger_source()` skip the copy when no local default or network subscription selects that source.

## Limits and Security

Local shared-memory sessions target single-machine inspection on macOS and Linux with explicit bounds:

| Limit | Value |
|---|---|
| Platform | macOS and Linux (`shm_open` POSIX shared memory) |
| Viewers per Local Session | 1 at a time |
| Views per Local Session | 64 (`1` to `63` byte names) |
| Slots per View | 3, or 1 for a series (`4096` local float capacity) |
| Default Rate Limit | `60.0` Hz (`kDefaultRateHz`) |

Every shared-memory segment and session file uses POSIX mode `0600`, which restricts access to the same local user. A local session opens no network socket. Use [Network Streaming](network-streaming.md) when multiple viewers attach at once or when your program runs on Windows.
