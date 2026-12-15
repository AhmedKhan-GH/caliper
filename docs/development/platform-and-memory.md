# Platform and Memory

Caliper renders GPU-resident tensors without CPU staging on Apple Silicon Metal and Windows NVIDIA Vulkan. It also streams local snapshots over POSIX shared memory and enforces strict host and model memory caps. This page covers platform renderers, Windows hardware verification, shared-memory layout, runtime call costs, DuckDB sizing, and interpretability memory guards.

## Metal Unified Memory

Apple Silicon shares one unified memory pool between CPU and GPU. A PyTorch MPS tensor already resides in an `MTLBuffer`, thus `src/host/renderer/metal_renderer.mm` reads that buffer in place without a copy. The adapter checks that the tensor is contiguous with `storage_offset() == 0`. It then casts the storage pointer to `id<MTLBuffer>` for a colormap compute pass (f32) or a blit (u8).

The Metal backend submits tensor updates and frame draws onto one `MTLCommandQueue`. Because Metal starts command buffers on one queue in commit order, draw passes always sample finished texels. Released resources stay alive until completion, and rapid re-updates serialize without per-texture sync objects. An `MTLSharedEvent` enters only when a stream-ordered producer passes a second queue in `CaliperTensor.stream`. See [Rendering](../instruments/rendering.md#metal-queue-commit-ordering) and [Zero-Copy Tensors](../python/zero-copy-tensors.md#sync-ladder) for the full handoff contract.

Set `CALIPER_METAL_STATS` to any value to record frame intervals, command-buffer GPU times, and update counts per path. Metal reads `GPUStartTime` and `GPUEndTime` for texture updates, view draws, and frames. When `CALIPER_METAL_STATS` is unset, Metal records nothing and attaches no completion handlers. At shutdown, the renderer prints one summary line to stderr beside copy counters.

```text
[metal] stats: 364 frames, ms p50 20.10 p99 21.21 max 348.49; updates compute 2 compute-imported 478;
gpu ms update p50 0.014 p99 0.114 max 0.270 (480), view draw p50 0.119 p99 0.390 max 0.528 (239),
frame p50 0.116 p99 0.472 max 0.924 (364); copies 224 (344024 bytes)
```

[](){#vulkan-and-cuda}
## Windows Vulkan and CUDA Interoperability

On Windows with an NVIDIA GPU, Caliper App renders through Vulkan (`src/host/renderer/vulkan_renderer.cpp`) and shares VRAM with CUDA. The app loads the CUDA driver interface from `nvcuda.dll` at run time (`src/host/renderer/cuda_driver.h`) and loads the Vulkan loader (`vulkan-1.dll`) through `volk`. Thus a build requires neither the CUDA Toolkit nor a preinstalled `Vulkan-Headers` package. A machine without an NVIDIA GPU runs the same binary through CPU-staged Vulkan paths.

```mermaid
flowchart LR
    t[Torch Tensor] -->|kernel writes image| img[Vulkan Image]
    t -->|copy| buf[Shared VkBuffer]
    buf -->|Vulkan pass| img
    t -->|CPU convert and upload| img
    img -->|ImGui samples| screen[Screen]
```

### Device Pairing

Vulkan and CUDA enumerate devices independently, thus Vulkan accesses a CUDA tensor only when both drivers identify the same physical GPU. The backend selects a Vulkan device and prefers a discrete GPU that exports external memory. It then scans CUDA devices and matches `VkPhysicalDeviceIDProperties::deviceUUID` against `cuDeviceGetUuid`.

When both UUIDs match, that pair becomes the interop pair and CUDA retains the device primary context that PyTorch uses. With no match, interop stays off and the backend never falls back to device 0, because the wrong GPU corrupts images. Vulkan still renders through CPU staging on hybrid laptops that pick an integrated GPU, on non-NVIDIA hardware, and on software drivers.

### Update Ladder

Interop separates shared memory from cross-queue work order. See [Rendering](../instruments/rendering.md#windows-update-ladder) for the instrument summary.

#### Direct Image Path

The first rung gives CUDA direct write access to the Vulkan image. Each texture allocates an exportable dedicated `VkImage`, imports it into CUDA once, maps it with `cuExternalMemoryGetMappedMipmappedArray`, and binds a surface object. Each update launches one CUDA kernel on the producer stream to read the tensor in place and write the image. No copy occurs, and no Vulkan compute pass runs.

- **Checked-in PTX kernels:** `src/host/renderer/kernels/cmap_direct.ptx` (built from `src/host/renderer/kernels/cmap_direct.cu`) embeds at build time and loads with `cuModuleLoadData`, so builds need no CUDA Toolkit. The kernels compile without fused multiply-add and without fast math to stay byte-exact to `map_f32_to_rgba8`.
- **Accepted tensors:** The direct path accepts a 4-byte-aligned f32 tensor of shape `(H, W)` with a colormap, or a u8 tensor of shape `(H, W, 4)`. The tensor shape must match the texture, and the image format must support CUDA arrays such as RGBA8. The caller checks tensor bounds against the CUDA allocation first so a bad read cannot poison PyTorch's context.
- **Double-buffered image swap:** After a frame samples a texture, the next update writes a second image and swaps them while `ImTextureID` stays stable. One image alone forces the producer stream to wait on the swapchain frame. A texture that no frame sampled yet stays single-buffered.
- **Offscreen canvas exclusion:** The offscreen canvas stays on the buffer path because it composites without frame timeline waits.

`last_device_path()` reports `direct-cmap` or `direct-blit` for this rung. If exportable image creation or CUDA import fails, the backend logs the reason once and uses the buffer path.

#### Buffer Path and CPU Staging

The second rung operates on buffers. Each texture owns a shared `VkBuffer` created with `VkExportMemoryAllocateInfo` and an opaque Win32 handle, imported into CUDA through `cuImportExternalMemory`. Each update checks byte bounds with `cuMemGetAddressRange` and copies the tensor inside VRAM with `cuMemcpyDtoDAsync`. A Vulkan pass then runs a colormap compute shader (`compute`) or `vkCmdCopyBufferToImage` (`blit`).

Because CUDA never touches an optimally tiled image here, the buffer path avoids image tiling and alignment limits. That safety costs one VRAM copy and one Vulkan pass. When no device path applies, or for CPU tensors, the tensor bridge converts on the CPU and uploads once.

#### `alloc_shared` and Imported Allocations

On Vulkan, `alloc_shared` returns a device-backed tensor via `HostRenderer::alloc_device_shared`, which binds the texture shared buffer as a CUDA pointer. Instrument kernels write that memory directly, and the update runs the buffer-to-image pass with zero copies of the data. Without CUDA interop, `alloc_shared` falls back to a CPU vector.

An [imported allocation](../python/zero-copy-tensors.md#imported-allocations) is a memory block exported by the instrument with `cuMemCreate` and a shareable handle. `import_allocation` duplicates the handle, imports it via `VkImportMemoryWin32HandleInfoKHR`, and unwinds cleanly on failure. `update_texture_from_alloc` reads the block at a byte offset with no copy (`compute-imported` or `blit-imported`). The f32 offset must align to `minStorageBufferOffsetAlignment`, and the u8 offset must align to 4 bytes. PyTorch 512-byte sub-allocations satisfy both alignment rules.

Vulkan imports only memory allocated as exportable with a Win32 handle, which excludes `cudaMalloc` allocations from PyTorch's caching allocator. For that reason Vulkan exports and CUDA imports on the buffer path, while the direct path reads any CUDA pointer in place. `ExportablePool` provides opt-in exportable allocations for instruments. DLPack (`CaliperTensor` plus `CaliperTensor.stream`) brings framework interoperability across JAX, CuPy, and MLX, but does not make caching-allocator memory exportable.

### Synchronization and Shaders

Producer CUDA work and Vulkan rendering run on separate queues, so the backend orders them on the GPU. Each texture owns a shared timeline semaphore (`VK_KHR_timeline_semaphore` exported as an opaque Win32 handle and imported via `cuImportExternalSemaphore`). On the buffer path, the CUDA copy signals `base+1`, the Vulkan pass waits on `base+1` and signals `base+2`, and the frame submission waits on `base+2`. On the direct path, CUDA signals the value that the frame waits on. A second frame-signaled timeline stops a kernel from a write to an image still sampled by a frame.

On the buffer path, `retire()` still waits on the frame thread if one texture updates before its previous command buffer finishes. The direct path removes that wait completely. When a producer passes a non-NULL stream, the copy and signal run on that stream and the adapter skips its full-device drain. If a device lacks `timelineSemaphore` or Win32 external semaphores, the backend falls back to synchronous mode (`cuCtxSynchronize` and a fence-waited Vulkan submit). Synchronous mode disables the direct path and reports no stream-ordered handoff.

An in-tree `glslang` compiles built-in Vulkan shaders to SPIR-V at build time through `caliper_compile_shader` in `CMakeLists.txt` so every generated header stays bit-identical. At run time, `tools/shaders/caliper-wgsl/` wraps pinned Naga 30.0.2 behind `tools/shaders/caliper-wgsl/include/caliper/wgsl.h`. `caliper_wgsl_module_create()` validates WGSL, `caliper_wgsl_module_binding()` and `caliper_wgsl_module_entry_point()` reflect metadata, and `caliper_wgsl_translate_msl()` or `caliper_wgsl_translate_spirv()` translate entry points with bounded errors and panic isolation. Callers free owned outputs with `caliper_wgsl_buffer_free()`, `caliper_wgsl_error_free()`, and `caliper_wgsl_module_destroy()`. CMake exposes the library as `caliper::wgsl` via `CALIPER_WGSL_LIBRARY`, `CALIPER_WGSL_DOWNLOAD`, or `CALIPER_WGSL_FROM_SOURCE` (see [Setup and Build](setup-and-build.md#cmake-presets-and-options)).

### Log Lines and Environment Switches

The Vulkan backend prints one-time lines tagged `[vulkan] device path:` to stderr so every run reports its active path.

| Log Line | Meaning |
|---|---|
| `sync mode: pipelined (shared timeline semaphores)` | Interop paired and timeline semaphores active |
| `sync mode: synchronous (timeline semaphores unavailable)` | Interop paired without GPU pipelining |
| `CUDA interop OK — zero-copy (kernel reads the tensor, writes the image)` | Direct image path active |
| `CUDA interop OK — GPU-resident (no CPU staging)` | Buffer path active with one VRAM copy |
| `CUDA interop OK — zero-copy (alloc_shared in place)` | In-place `alloc_shared` update active |
| `import path OK — zero-copy (imported allocation in place)` | Imported allocation path active |
| `direct image: ... using the buffer path` | Direct setup failed for a texture |
| `external-memory interop unavailable`, `tensor not CUDA-resident` | CPU staging fallback active |

Two environment variables control Vulkan runtime behavior and telemetry:

- `CALIPER_VULKAN_NO_DIRECT`: Any value disables the direct image path so every update runs on the buffer path.
- `CALIPER_VULKAN_STATS`: Any value records frame intervals and update stalls and prints `[vulkan] stats: N frames, ms p50 .. p99 .. max ..; updates direct .. buffer ..; kernel waits on a frame ..; retire blocks .. (.. ms total)` at exit.

Caliper has no fallback renderer. When Metal on macOS or Vulkan on Windows cannot start, the app prints the backend failure reason and exits with status 1 (see [Rendering](../instruments/rendering.md#no-fallback-renderer)). On WebGPU in Caliper Web (`src/host/renderer/webgpu_renderer.cpp`), Caliper destroys released textures once their last submit completes. It also releases texture views at frame end after ImGui drops bind groups and pools released point buffers by power-of-two capacity.

[](){#windows-verification}
## Windows Hardware Verification

Run this checklist on a Windows machine with an NVIDIA GPU after changes to Vulkan, CUDA, or torch adapters. Specifically, test edits to `src/host/renderer/vulkan_renderer.cpp`, `src/host/tensor_bridge.cpp`, and CUDA kernels because macOS excludes those paths.

```mermaid
flowchart LR
    build[Build] -->|binaries| test[Run Tests]
    test -->|no skips| run[Run Instrument]
    run -->|log lines| record[Record Results]
```

### Hardware Requirements

Verify the test machine before you configure:

- **NVIDIA GPU and current driver:** The driver supplies `vulkan-1.dll` and `nvcuda.dll`.
- **Interactive desktop session:** Hidden Vulkan test windows fail inside some remote desktop sessions and cause skips.
- **Build tools:** Visual Studio 2022 (MSVC x64 developer command prompt), CMake 3.25 or later, Ninja, and Git.
- **CUDA Toolkit for torch CUDA tests:** CUDA 12.4 or newer selects `cu124`, 12.1 to 12.3 select `cu121`, and 11.8 to 12.0 select `cu118`. Without a toolkit, CMake selects CPU LibTorch.
- **Single visible NVIDIA GPU:** On a hybrid laptop, assign Caliper to the high-performance GPU in Windows graphics settings so Vulkan pairs with CUDA.

### Build and Test Checklist

Initialize submodules once with `./init-submodules.sh` in Git Bash or `init-submodules.bat` in Command Prompt. Then configure and build with `CALIPER_BUILD_INSTRUMENTS=ON` to compile `examples/hello_world` and `examples/mnist` inside the core build.

```bat
init-submodules.bat
cmake --preset release -DCALIPER_BUILD_INSTRUMENTS=ON
cmake --build --preset release
ctest --preset release --output-on-failure
ctest --preset release -L gfx --output-on-failure
```

| Test Rows | Coverage | Requirement |
|---|---|---|
| `gfx/Vulkan` | CPU-staged matrix on Vulkan, byte-exact to CPU reference | Any Vulkan driver |
| `gfx/Vulkan+CUDA` | Direct kernels, buffer compute, mixed paths, bounds refusal, semaphore bursts, `alloc_shared`, imports, and timing | One UUID-paired CUDA GPU |

Iterate on device rows with `caliper_gfx_tests -tc="gfx/Vulkan+CUDA*"`. When a GPU case skips, the test binary prints `[caliper-tests] skipped N of M test cases ...` and exits with code 77. Set `CALIPER_REQUIRE_GPU=1` on NVIDIA hardware so skips such as `no Vulkan ICD` or `no CUDA interop / not single-GPU` fail the run. Never relax a byte-exact comparison against `map_f32_to_rgba8`.

### Runtime Logs, Stats, and Validation

Launch `.\cmake-build-release\caliper.exe` from a terminal to inspect stderr. Open `MNIST Example` (`ai.caliperapp.mnist`) and start training in the window. Confirm `[renderer] vulkan`, the `sync mode: pipelined` line, and the expected `CUDA interop OK` or `import path OK` lines.

Compare two configurations of the same binary with `CALIPER_VULKAN_STATS=1`: default (direct path) and `CALIPER_VULKAN_NO_DIRECT=1` (buffer path). Alternate runs to isolate laptop thermal limits and compare against [Vulkan and CUDA Costs](#vulkan-and-cuda-costs). After descriptor, pipeline, or parameter-block changes, install the Khronos Vulkan validation layers separately and run once with `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`.

Record the commit SHA, preset, tree cleanliness, GPU model, driver version, Windows version, CUDA toolkit version, and LibTorch variant. Also record CTest counts, skip summaries, `[renderer]` and `[vulkan]` log lines, `CALIPER_VULKAN_STATS` lines, and any unrun configurations.

[](){#live-session-layout}
## Live Shared-Memory Session Layout

A local macOS live session connects a Caliper Py producer and a viewer through one JSON session file and POSIX shared-memory segments. Every process wraps each mapped segment into one shared-storage `MTLBuffer` with `newBufferWithBytesNoCopy` for zero-copy GPU reads.

```mermaid
flowchart TB
    file[("Session File")] -->|names| ctl[("Control Table")]
    file -->|names| view[("View Segment")]
    ctl -->|up to 64 rows| row[View Row]
    view -->|first page| head[Header Page]
    head -->|then 3 slots, 1 for a series| slot[Slot]
    slot -->|holds| pay[Payload]
    slot -->|optional| aux[Aux Region]
    slot -->|256 bytes| stats[Stats Region]
```

### Session File

The client writes one JSON file per session in `<data_root>/live/`. Linux uses `session-<pid>-<token>.json` and adds a number before the extension if the name is in use. macOS uses `<pid>.json` and adds the session token for another session in the same process. The root resolves from client `data_dir` first, then `CALIPER_DATA_DIR`, and finally the Caliper App data directory (`~/Library/Application Support/Caliper` on macOS, or the Caliper C++ view part `data_dir`).

The client writes the file atomically on open and on each view change, and removes it on close. The file records the PID, start time, session token, script name, views, and segment names. The list uses the Unix timestamp to sort records. Linux uses the locks to check ownership.

### Shared Memory, Permissions, and Cleanup

The client creates page-aligned POSIX shared-memory segments with mode `0600` (same-user access only, as [Live Streaming](../python/live-streaming.md#security) states). The control segment `/<session>-ctl` stores a session header and up to 64 view rows guarded by a `generation` seqlock. The client writes `magic` last so a value of `0` signals startup in progress.

Each view owns one segment `/<session>-v<id>` that starts with a header page of atomic sync words. Three slots follow that header, or 1 ring slot for a series. Each slot holds a payload, an optional auxiliary region, and a 256-byte stats region. The client removes its segment names on close. If a client dies, the next session list checks the owner of each view before it removes the name (see [Session Ownership on Linux](#session-ownership-on-linux)). If cleanup fails, the session file stays available for the next attempt. The viewer only maps segments, and every shared struct carries `magic`, `version`, and `struct_size` so incompatible readers refuse it safely.

Each payload starts on a page boundary. The client aligns the auxiliary and stats regions to 256 bytes. A v2 reader accepts any `float` alignment for these regions if they fit in the segment and do not overlap.

### Session Ownership on Linux

On Linux, a lock proves that a producer is alive. A PID does not, because two PID namespaces can share one user and one `/dev/shm`, and a process in one namespace cannot see a PID from the other. The producer takes an exclusive `flock` on the control segment before it links the name, and it holds the lock until it unlinks the name. The kernel releases the lock when the producer dies. Cleanup removes a session only when the control is complete and its producer lock is free. No PID result overrides a lock that has a holder.

A lock belongs to an open file description, and a fork child shares the descriptions of its parent. A shared mapping also holds a reference to its description. Thus each lock uses a description of its own that no mapping comes from. A fork handler closes the lock descriptor in each fork child, and `O_CLOEXEC` closes it on `exec`. A child that some other mechanism creates can keep the lock. Then the session counts as alive until that child exits.

A view has no lock. The control outlives its views, and the client links only complete objects, so the control vouches for each view that its table names. Cleanup leaves an object that is not a complete view of the dead producer. When a view name is already in use, the client leaves that object in place and gives the new view the next id.

The reader takes an `F_OFD_SETLK` lock on byte 1 of the control segment for as long as it is attached. This lock admits one reader, and the heartbeat reports only demand. The session list tests the lock with `F_OFD_GETLK`, which takes no lock, and it reports a viewer while the lock has a holder. A pending CUDA read keeps the lock until it releases its slot claim, also after its source detaches. Thus a second reader cannot clear that claim while a kernel still reads the slot.

One cleanup at a time holds an `F_OFD_SETLK` lock on byte 0. The client and the viewer use `<data_root>/live/.lock` to coordinate file names, updates, and cleanup. The client waits for this lock, but the session list does not wait.

Linux records include `"record_lock": true`. Older viewers skip these records, and older producers use a different file name. To attach an older viewer, use the session token.

The producer locks each new record before publication. It keeps the old record locked until the replacement takes its name. The record identifies the shared memory directory and the control segment by device and inode. A viewer that cannot see the same directory leaves the record in place. The control lock establishes ownership when the control matches. If the control is absent, the record lock protects the file. A legacy record without a matching control supplies no proof of death.

macOS has one PID namespace and no file locks on POSIX shared memory. There, the PID in the control and the heartbeat keep their functions.

### Protocol Constants and Shared Structs

All constants, enums, flags, and append-only shared structs live in `include/caliper/live.h`.

<!-- c-api ids include/caliper/live.h CALIPER_LIVE_PROTOCOL_VERSION CALIPER_LIVE_*_MAGIC CALIPER_LIVE_MAX_VIEWS CALIPER_LIVE_SLOTS CALIPER_LIVE_NAME_MAX CALIPER_LIVE_SEGNAME_MAX CALIPER_LIVE_SESSION_MAX CALIPER_LIVE_SCRIPT_MAX CALIPER_LIVE_STATS_BYTES CALIPER_LIVE_SLOT_NONE CALIPER_LIVE_ATTACH_WINDOW_NS -->

<!-- c-api types include/caliper/live.h CaliperLiveKind CaliperLiveEntryState CaliperLiveSessionState level=4 -->

Snapshot slot flags occupy the `flags` field of each slot header:

<!-- c-api ids include/caliper/live.h CALIPER_LIVE_SNAP_* -->

The control segment and view segments carry these append-only structs:

<!-- c-api types include/caliper/live.h CaliperLiveControl CaliperLiveViewEntry CaliperLiveSlotMeta CaliperLiveSegmentHeader level=4 -->

### Lock-Free Slot Synchronization

The viewer updates a heartbeat in the control table on each poll. `caliper_live_client_attached` checks that heartbeat, and with no attached viewer the client skips snapshots completely. Each snapshot performs one GPU-to-GPU copy on the PyTorch stream into a free slot while the viewer samples at its own frame rate.

Publish and claim operations are lock-free through `seq_cst` atomic stores on shared memory. The viewer holds at most two claims per view: `viewer_reading_slot` (the current applied snapshot) and `viewer_prev_slot` (the previous snapshot until its GPU read retires). After a snapshot that the viewer did not adopt, `viewer_prev_slot` can hold the same slot as `viewer_reading_slot`. The client writes only a slot that is not `published_slot`, not claimed, and not in flight. If no slot is free, the client drops the new snapshot and increments `dropped_client`.

After a polled `torch.mps.Event` signals snapshot completion, the client populates slot metadata, stores `published_slot` with `seq_cst`, and increments `seq` with release order. When the viewer sees a new `seq` and holds no previous claim, it stores its current claim in `viewer_prev_slot`. It then loads `published_slot`, stores `viewer_reading_slot` with `seq_cst`, and checks `published_slot` again in a retry loop. `caliper_core_live_view_read_done` polls completion handles without a wait. Because claim words track one reader, each local session supports one viewer.

### Slot Claims

Slot retention duration depends on how each view kind consumes payload memory.

| Kind | Payload Read | Slot Release |
|---|---|---|
| Heatmap, image | Once per apply into the view texture, and by the hover while the view shows it | When the view adopts a later snapshot and the device update of the apply that read the slot has finished |
| Points | Redrawn on GPU on payload, camera, or resize change | Current slot stays claimed and previous slot releases after its last frame retires |
| Series | Append-only single ring slot copied for the visible window | Never claimed |
| Histogram | Bin counts copied at apply | Immediate |

[](){#versions}
### Protocol Versions and Threading

The live shared-memory protocol is version 2 in `include/caliper/live.h`, and embed typed views are version 1.3 in `include/caliper/live_views.h`. Shared structs are append-only, and readers reject mismatched magic, mismatched protocol version, or smaller `struct_size`. Dtype codes match `CaliperDType` in `sdk/include/caliper/tensor.h`.

The session client and reader share one POSIX implementation on macOS and Linux.
On Linux, the client reserves space in an unnamed file in `/dev/shm` before the first write.
It initializes the header before it links the file to the POSIX name.
The client records each view name in the control table before the link. Readers see the row only after the client completes the table update.
The Linux client gives callers the CPU address through `host_ptr`.
On macOS, each Metal buffer keeps its mapping until the last reference to the buffer ends.

The private Linux CUDA reader requires a session file with the same token, producer PID, start time and boot identity as the control segment.
It compares stored values and makes no process lookup.
It checks both pageable memory attributes on the device of the active stream.
The kernel reads the payload, optional point labels and published statistics at their addresses in the reader mapping.
The file size, view shape and segment header bound each region.
A series uses one unclaimed slot and stays on the CPU.

The reader records an event after the last read on that stream.
Each pending read shares the reader lock with its source.
The claim, the view mapping and the reader lock stay valid through completion, even after detach, view replacement or producer exit.
If an event fails, the reader tries to drain the stream.
If the drain also fails, it keeps the claim, the mappings and the reader lock until process exit.

Client calls run from one thread at a time per client and serialize under the Python GIL. `caliper_live_client_attached` and session list functions are thread-safe. Viewer calls (`caliper_core_live_*`) run on the frame thread only.

| Component | Identifier | Source |
|---|---|---|
| Snapshot Ring | `SnapshotRing` | `python/caliper/_ring.py` |
| Session Transport | `SessionTransport` | `python/caliper/live.py` |
| Window Transport | `WindowTransport` | `python/caliper/_inproc.py` |
| Session Reader | `ShmSource` | `src/host/live/live_session.cpp`, `src/host/live/live_source.h` |
| Viewer Core | `live_core` | `src/host/live/live_core.cpp` |
| Hosted Viewer | Hosted Caliper C++ view part | `src/host/live/live_attach.h` |
| Caliper C++ | `caliper_core_live_apply()` | `include/caliper/live_views.h` |

## Performance and Memory Budgets

This section summarizes measured host, Python, and GPU costs alongside the explicit memory budgets for DuckDB stores and interpretability workloads.

[](){#python-calls}
### Host and Python Call Cost

With no viewer attached, 100,000 calls per benchmark row (`python/bench/bench_call_cost.py` on Apple Silicon with MPS tensors) measure sub-microsecond cost for view calls. Scene calls cost a few microseconds because they validate host metadata only. `caliper.histogram` bins with `index_add_` rather than `torch.histc`, because `torch.histc` on MPS triggers a 15 to 53 ms queue drain.

| Call or Path | Median Cost | Tail or Notes |
|---|---|---|
| `caliper.step()` (empty queue) | 22 ns | Counts the step only |
| `caliper.series(1.0)` (no viewer) | 0.125 µs | p99 0.209 µs |
| `caliper.show` (no viewer) | 0.167 µs | p99 0.291 to 0.292 µs |
| `scene.mesh`, `scene.lines`, `scene.points` (no viewer) | 2.33 to 2.83 µs | p99 3.08 to 3.63 µs, host metadata checks only |
| `caliper.show` with MPS snapshot (256² to 2048²) | 35 to 57 µs | Flat with size, skipped call 1.7 to 2.2 µs |
| Hub relay (512 × 512 heatmap, 60 Hz, 4 viewers) | 1.4 ms | p99 below 3 ms at 240 MiB/s (`caliper_tests`) |
| Native 1024² f32 embed view (`WAIT_GPU` vs CPU) | 0.174 ms vs 0.680 ms | 2048² is 0.270 ms Metal vs 2.991 ms CPU staging |

[](){#live-streaming-overhead}
### Live Streaming

Benchmarks in `python/bench/` (M5 Max, 18 cores, 64 GB RAM, `TinyCNN` plus an in-place f32 weight) compare live streaming against a commit-matched control. Because `torch.mps.Event.record()` commits PyTorch's command buffer early, a plain baseline without events understates baseline throughput by 40 to 75 percent. Against the commit-matched control at 60 Hz, Caliper keeps 98.3 to 99.5 percent throughput in own-window mode and 98.1 to 99.4 percent in attach mode. Median step-to-screen latency is 19 to 40 ms (mostly PyTorch queue depth) with 0.000 MB extra `torch.mps.current_allocated_memory()`.

`python/bench/probe_foreign_mtlbuffer.py` verified foreign `MTLBuffer` import via `torch.from_dlpack` (`kDLMetal`). A 1024 × 1024 snapshot costs 0.057 ms on CPU compared with 3.6 ms for a synchronous drain. On Caliper API (`src/host/api/api_server.h`, `src/host/api/app_api.h`, `src/host/builder/app_session.h`, `src/host/api/session_gateway.h`), one hub thread answers requests without waits on the app. The frame thread drains commands, and a worker thread encodes PNG captures. On persistent `caliper.data.v1` stores, repeated `CREATE OR REPLACE TABLE` calls grow the write-ahead log and slow rebuilds from 80 ms to 500 ms. Use `TEMP` tables for transient updates instead, and see [View Calls](../python/view-calls.md#call-cost) for user call budgets.

### Vulkan and CUDA Costs

Measured on an RTX 500 Ada laptop GPU (driver 596.47, Release build):

- **Direct versus buffer path:** On `MNIST Example` (`ai.caliperapp.mnist`, 20 s per run), training throughput stays flat across both paths. The direct path removes 2.5 to 3.5 s frame-thread stalls in `retire()`. Frame time p99 drops from 19.8–22.5 ms to 12.8–19.3 ms, while p50 stays at 8.3 ms under vsync.
- **Double buffering:** One image per texture forces about 97 percent of kernels to wait on a frame. Thirty-second training then drops from 1,407 steps to 880–897 steps.
- **Update cost by size (call / done):** `256 × 256` takes 57 / 265 µs on buffer and 30 / 65 µs on direct. `4096 × 4096` takes 100 / 1971 µs on buffer and 51 / 1391 µs on direct (`tests/test_torch_adapter.cpp` and `gfx/Vulkan+CUDA`).
- **Texture lifecycle:** Texture create and release cost about 1 ms at instrument sizes, and release waits for queue idle.

### DuckDB Sizing

DuckDB defaults to all hardware threads and 80 percent of physical RAM per database instance. Because Caliper App opens three stores (`metrics`, `artifacts`, and `data`) beside UI rendering, jobs, and ML workloads, `src/host/duckdb_sizing.h` computes bounded defaults. `src/host/duckdb_config.h` applies those RAM and core-based limits to `DBConfig`.

| Store | RAM Share | Memory Range (Decimal MB/GB) | Thread Share | Thread Range |
|---|---|---|---|---|
| `metrics` | 2% of RAM | 512 MB to 4 GB | `cores / 4` | 1 to 4 |
| `artifacts` | 1% of RAM | 256 MB to 2 GB | `cores / 16` | 1 to 2 |
| `data` | 25% of RAM | 2 GB to 32 GB | `cores / 2` | 2 to 16 |

If physical RAM cannot be read, the memory floor applies. Global overrides `CALIPER_DUCKDB_THREADS` (integer 1 to 1024) and `CALIPER_DUCKDB_MEMORY_LIMIT` (DuckDB size string such as `4GB`) apply to all three stores. Per-store variables (`CALIPER_DUCKDB_METRICS_*`, `CALIPER_DUCKDB_DATA_*`, and `CALIPER_DUCKDB_ARTIFACTS_*` with `_THREADS` or `_MEMORY_LIMIT`) win over the global variables. An invalid thread value logs one line to stderr and falls back to the computed default.

### Interpretability Memory Budgets

TransformerLens, SAE, and circuit-tracing workloads use `MemoryGuard` in `python/caliper/interp/_memory.py`. On MPS, the default limit is Metal's recommended working set. `MemoryGuard` sets the Torch memory fraction to the limit divided by the working set, with a maximum of one. On discrete CUDA, the default device limit is total device memory. The separate host limit defaults to 80 percent of physical RAM. The CPU limit uses the same RAM share.

On Linux, a request for `cuda` uses the current Torch device for the shared pool decision. If that device is integrated, the guard keeps it for all checks. For other devices and on Windows, Torch resolves `cuda` at each check. An explicit device index stays fixed on both platforms.

The two pageable-memory attributes identify access through host page tables on Linux. The integrated attribute identifies a shared physical memory pool. For an integrated device, `MemoryGuard` uses one limit of 80 percent of physical RAM after the cgroup v2 `memory.max` cap. An explicit `limit_gb` takes precedence over `CALIPER_INTERP_MEMORY_BUDGET`, which takes precedence over the default. Caliper App derives the same limit in `src/host/machine_budget.h`. `MachineBudget::shared_limit_bytes` holds it for an integrated device, and `shared_headroom_bytes` gives the room that stays after resident memory and CUDA reservations. That room is never more than `MemAvailable` or the room in a cgroup. A cgroup limit of zero is a capacity of zero.

The shared pool estimate adds process RSS and the device bytes that the standard Torch allocator reserves. RSS already includes resident shared mappings. A reservation compares only the requested increase with Linux `MemAvailable` and the space left under each visible cgroup limit. Each finite limit and its `memory.current` give the available space for that cgroup. A zero limit or zero available space prevents any increase. If a measurement is unavailable, the other limits and pressure checks still apply.

By default, each call to `MemoryGuard.check()` measures memory. With `force=False`, the guard can reuse a measurement for 15 seconds. At normal pressure, the guard checks pressure every 15 seconds. After a warning, the next measurement also checks pressure. The guard writes JSON telemetry to stderr. On macOS, the probe reads the process footprint and the kernel pressure level. Windows uses memory resource notifications. Warning pressure shrinks caches. Critical pressure or a budget excess raises `CleanStop`.

On Linux, the probe reads PSI from `/proc/pressure/memory`. The `some` stall signal can cause a warning. The first `full avg10` value above 60 percent starts a monotonic timer. A later value above 60 percent causes critical pressure when the elapsed time is at least 30 seconds. The timer keeps its start across delays between valid high samples. The kernel computes `avg10` as a moving average with a period of 10 seconds. When two high samples are more than 10 seconds apart, they do not show the pressure between them. The timer then continues only if the cumulative `full` stall time shows a mean above 60 percent for that interval. Caliper Py also samples every 0.5 seconds while the timer runs. Both implementations check the cumulative stall time after a gap. A value at or below 60 percent, a missing or invalid metric, or an invalid or backward clock clears the timer. [systemd 255 Manual](https://www.freedesktop.org/software/systemd/man/255/oomd.conf.html) · [systemd 255 Implementation](https://github.com/systemd/systemd/blob/v255/src/oom/oomd-util.c#L66-L100)

An increase in the cgroup v2 `memory.events` counter `high` causes a warning. Increases in `max`, `oom`, or `oom_kill` cause critical pressure. `CALIPER_MEMORY_PRESSURE_OVERRIDE` sets the reported pressure immediately.

`BudgetMemory` wraps an active `MemoryGuard` with a tighter scoped cap for sub-tasks, and `StopControl` converts `SIGINT` and `SIGTERM` into boundary `CleanStop` exits. On macOS MPS, `autorelease_scope()` and `mps_batch_pool_scope()` push and pop Objective-C autorelease pools (`objc_autoreleasePoolPush` and `objc_autoreleasePoolPop`) around batch attribution calls. Temporary Metal objects thus drain promptly after each batch instead of growth across batches.
