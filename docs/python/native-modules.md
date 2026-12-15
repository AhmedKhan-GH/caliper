---
kind: concept
---

# Native Modules

The [Linux wheel](../development/setup-and-build.md#linux-training-build) includes three native extensions. `caliper._netio` sends network streams, `caliper._live` manages local sessions, and `caliper._producer` runs GPU programs. The macOS wheel also includes `caliper._native` for windows and offscreen views. Each extension loads when a script uses its feature.

```mermaid
flowchart TB
    pkg["Caliper Py"]
    pkg -->|window, offscreen| native["caliper._native"]
    pkg -->|local live session| live["caliper._live"]
    pkg -->|serve, connect| netio["caliper._netio"]
    pkg -->|GPU derive passes| prod["caliper._producer"]
    native --> embed["Caliper C++ View Part C Interface"]
    live --> shm["POSIX Shared Memory"]
    netio --> ws["Caliper Net WebSocket"]
    prod --> wgsl["caliper-wgsl and Vulkan or Metal"]
```

Each native extension isolates one runtime subsystem behind a narrow nanobind boundary so importing `caliper` stays fast and never pulls in AppKit, GLFW, Metal, or PyTorch prematurely.

## Extension Overview

| Module | Source File | Primary Role | Load Trigger |
|---|---|---|---|
| `caliper._native` | `python/src/_native.mm` | In-process `libcaliper` core, window, offscreen canvas, and Metal rendering | `caliper.window()`, `caliper.offscreen()`, or native constants |
| `caliper._live` | `python/src/_live.cpp` | POSIX shared-memory live session client, DLPack slots, and discovery | First view call (default) or `caliper.session()` |
| `caliper._netio` | `python/src/_netio.cpp` | GIL-free WebSocket server and hub client for the Caliper Net wire protocol | `caliper.serve()` or `caliper.connect()` |
| `caliper._producer` | `python/src/_producer.cpp` (Linux), `python/src/_producer.mm` (macOS) | Headless WGSL compute for programs, pieces, and operators | First GPU program or piece sent to a watched run |

## Caliper C++ View Part Core

`caliper._native` binds the Caliper C++ view part C interface (`caliper/embed.h`) and typed live views (`caliper/live_views.h`). It exposes `Core`, `SharedBuffer`, `colormap_lut`, `is_main_thread`, and `monotonic_ns` to `python/caliper/_inproc.py`. One process owns at most one `Core` instance, as the Caliper C++ view part contract requires.

In `caliper.window()` mode, `_native` creates a GLFW window, hands its `NSView` to `attach_canvas`, and starts a dedicated C++ render thread. All `libcaliper` core calls run on that render thread while GLFW input callbacks collect AppKit events on the main thread. Each snapshot slot is a `SharedBuffer` backed by a Caliper-allocated shared `MTLBuffer` exported through DLPack (`kDLMetal` for MPS, `kDLCPU` for CPU). Thus `live_apply` and `view_tensor` render with zero copies, and ARC retains buffers without needing the GIL.

In `caliper.offscreen()` mode, `_native` runs synchronously on the calling thread over an offscreen canvas. Every view update finishes and renders before returning, which backs `render()`, `read_pixels()`, `view_readback()`, and `live_view_readback()` for tests and benchmarks.

## Shared-Memory Client

`caliper._live` binds the client side of the local live-session protocol (`caliper/live.h`) and backs `python/caliper/live.py`. The Linux wheel builds this module from the POSIX client. The macOS module uses a Metal bridge in `python/src/_live.mm`. It exports `Client`, `Segment`, `list_sessions`, `data_root`, `now_ns`, `registry_id_of_buffer`, `shm_exists`, and `cuda_slots_supported`. The local session uses `cuda_slots_supported` to accept a CUDA device. Thus this route does not need `caliper._netio`.

`Client` creates the control shared-memory segment and writes a JSON record in `live/` with mode `0600`. Its `attached()` method reads the viewer heartbeat with one atomic load so unattached view calls return immediately. `Segment` maps one view's shared-memory segment (3 slots, or 1 for a series) and returns DLPack capsules over the segment's shared `MTLBuffer` or POSIX mapping (CPU and supported Linux CUDA devices).

Each capsule retains a reference to its `CaliperLiveSegment` inside its DLPack deleter. As a result, a PyTorch tensor created with `torch.from_dlpack` keeps the shared mapping and `MTLBuffer` valid until PyTorch frees its last storage alias, even after `remove()` or `close()`. The publisher retains CUDA slots and their inputs until the writer stream completes. `list_sessions()` scans `live/` and automatically reclaims stale segments from exited scripts.

## Network I/O Engine

`caliper._netio` implements the GIL-free sender and receiver for the Caliper Net wire protocol behind `caliper.serve()` and `caliper.connect()`. It exports `Server` and `set_watch_capabilities` to `python/caliper/_net_native.py`. One C++ network thread handles TCP connections, HTTP static assets, WebSocket upgrades, handshakes, and ping timers. The same thread runs latest-wins snapshot queues, coalesced series deltas, binary frames, and outbound hub connections (`connect_upstream()`).

The native sender frames data outside Python to avoid GIL contention with the training loop. For MPS, the Python training thread reduces due snapshots on the device and queues non-blocking copies to pinned host buffers. For CUDA, the snapshot plan copies tensors to the CPU. The pump thread waits in `Server.control()` with the GIL released. It polls `torch.mps.Event.query()` for pending MPS copies and passes completed bytes to `publish()` or `series_append()`.

When `caliper._netio` is not built or when `CALIPER_NETIO=0` is set, `caliper.serve()` automatically falls back to the pure-Python `websockets` transport in `python/caliper/_net.py` and prints a one-time notice to standard error. `caliper.connect()` requires `_netio` and raises `RuntimeError` when the native module is absent.

## GPU Derive Runtime

`python/caliper/_programs.py` loads `caliper._producer` on demand. Both platforms use `python/src/_producer_binding.inc` to call the runtime in `src/host/producer/`. Scripts that only stream ordinary views do not need this module.

On macOS, `Runtime` opens a Metal queue on the device of the first bound tensor. On Linux, the model thread opens a Vulkan queue on the device with the same UUID as the CUDA device. Both backends use `caliper-wgsl` to compile shaders. WGSL validation, the binder, and the graphics layer each enforce read-only access to input tensors.

Linux programs need [compatible CUDA storage](../agents/gpu-programs.md#linux-cuda-inputs). If a tensor uses the default PyTorch CUDA allocator, the producer reports `program.import_refused`. Network streams can still send that tensor.

`_producer` imports PyTorch tensors in place from DLPack capsules without copying bytes, executes due derive passes on its command queue, and hands outputs back as DLPack capsules over runtime-owned buffers. Any sandbox violation or runtime error raises `ProducerError` with a structured error code, source location, and message so the panel displays the refusal without crashing the training script. Build options for all four native modules live in [Setup and Build](../development/setup-and-build.md).
