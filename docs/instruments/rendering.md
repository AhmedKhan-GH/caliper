# Rendering

Caliper renders tensors that already live on the GPU, thus its host renderer uses native graphics backends that reach device memory directly. OpenGL cannot do this on macOS because macOS deprecated OpenGL at version 4.1 and exposes no direct path to PyTorch MPS memory. Without a native GPU renderer, every macOS tensor would pay a CPU round trip before display.

```mermaid
flowchart LR
    instrument -->|CaliperTensor| bridge
    bridge -->|update| renderer
    renderer -->|CaliperTextureId| instrument
    instrument -->|ImGui::Image| ImGui
```

The instrument hands a tensor to the bridge, and the renderer updates a texture that the instrument displays through ImGui.

To preserve Instrument ABI stability, Caliper keeps all graphics backends out of the contract. The internal `HostRenderer` seam hides platform backends, and each backend updates textures in its native way. [Zero-Copy Tensors](../python/zero-copy-tensors.md) explains how a tensor reaches pixels without a CPU round trip and lists the cost of each path. Core contributors read [Graphics and Pieces](../development/graphics-and-pieces.md) for the internal `caliper_gfx` layer, Naga shaders, `ScenePieces`, and `DrawRuntime`.

## Graphics Backend Independence

Instruments written in C++ render only through ImGui and ImPlot and never issue raw Metal, Vulkan, or WebGPU calls. An instrument passes a [`CaliperTensor`](tensor-and-arrow-headers.md#tensor-header) to the tensor bridge and receives an opaque `CaliperTextureId`. Caliper App keeps an internal table from each `CaliperTextureId` to a backend texture handle. Thus the identifier is never a raw Metal or Vulkan pointer. Because the contract hides the backend completely, backend changes require no epoch bump and no instrument rebuild.

`HostRenderer` (`src/host/renderer/host_renderer.h`) is a host-internal interface invisible to Instrument ABI. The app selects one platform backend at startup.

## Backends

| Backend | Selection | Update Path | Notes |
|---|---|---|---|
| Metal | Default on macOS | Compute pass (`f32` with colormap) or blit (`u8`) reads the MPS `MTLBuffer` in place | No CPU staging |
| Vulkan with CUDA Interop | Default on Windows | CUDA kernel writes the Vulkan image directly ([Windows Update Ladder](#windows-update-ladder)) | Details in [Platform and Memory](../development/platform-and-memory.md) |
| WebGPU | Caliper Web (`web/wasm`) | WGSL compute pass colormaps the CPU snapshot into the texture | Browser only ([WebGPU Backend](#webgpu-backend)) |

Vulkan supplies the Windows app interface and tensor textures today without a scene draw path. Metal is the sole desktop backend on macOS, and Vulkan is the sole desktop backend on Windows. [No Fallback Renderer](#no-fallback-renderer) defines behavior when a backend cannot start. Every backend produces byte-identical pixels for the same tensor, and the graphics test suite compares backend readbacks against the CPU reference conversion.

## No Fallback Renderer

Caliper renders with Metal on macOS, Vulkan on Windows, and WebGPU inside Caliper Web. Caliper has no native fallback renderer because the OpenGL renderer no longer exists. When the platform renderer cannot start, such as on a virtual machine without GPU access or a broken driver, startup fails cleanly. `HostRenderer::start_error()` records the backend cause (such as `no Metal device` or `no Vulkan device with a graphics queue`), and each native entry point refuses:

- **Caliper App:** Prints the start refusal with the platform renderer name and `start_error()` reason to standard error, then exits with code 1.
- **Caliper CLI (`caliper shot`):** Prints the same start refusal after an offscreen prefix and exits with code 1.
- **Caliper Embed:** `caliper_core_attach_canvas` returns `0` and writes the start refusal into `caliper_core_last_error`, while the core stays usable.

`CALIPER_RENDERER=gl` asks for the removed OpenGL renderer and fails before renderer creation. The app and `caliper shot` print the refusal and exit with code 1, while `caliper_core_create` logs the refusal and returns `NULL`. Linux has no native renderer today, so all three entry points report that Caliper draws with Metal on macOS and Vulkan on Windows. [Refusal Messages](../reference/refusal-messages.md#renderer-refusals) lists every refusal message. The test variable `CALIPER_TEST_RENDERER_FAIL=1` forces `HostRenderer::init()` and `canvas_init()` to fail before device access so tests check refusals on active GPUs.

## WebGPU Backend

Caliper Web compiles the native view layer to WebAssembly, and `src/host/renderer/webgpu_renderer.cpp` runs it behind `HostRenderer` through standard `webgpu.h`. The custom elements perform all WebGPU rendering in the browser. The TypeScript `<caliper-view>` element uses Canvas 2D when the WebGPU module does not run ([Renderer Selection](../web/browser-elements.md#renderer-selection)). The renderer owns only the canvas surface, the frame loop, and ImGui calls through `imgui_impl_wgpu` with nearest sampling for magnified heatmap cells. Every live-view resource and draw passes through the [Graphics Layer](../development/graphics-and-pieces.md#graphics-layer), whose WebGPU backend (`src/host/renderer/webgpu_backend.cpp`) shares the renderer's device and queue:

- **Textures:** Image and heatmap views use layer `RGBA8` textures. Because browser snapshots arrive in host memory, the bridge calls `tex_update_mapped_from_host` (native backends leave this hook `false`). The renderer uploads values to a layer buffer and dispatches one WGSL compute pass (`src/host/renderer/webgpu_programs.h`) whose threshold tests match `map_f32_to_rgba8` byte for byte.
- **Points:** The points view draws through `points@1` on the graphics layer, identical to native Metal. Because browsers cannot import host memory in place, the backend copies each payload buffer, counts its bytes, and reports `points-cpu-staged` ([Points View](../development/graphics-and-pieces.md#points-view)).
- **Lifetimes:** The layer destroys a released texture after its final submit completes. It also holds the texture view until frame end so ImGui drops temporary bind groups first. Module self-checks use asynchronous layer readbacks.

`WebGpuBackend` implements the full `caliper_gfx::Backend` contract on `webgpu.h`. It keeps power-of-two buffers in a spare pool capped at 64 MiB and 16 buffers, explicit bind group layouts, and render and compute pipelines. It also supports a per-submit uniform arena, 32-bit indexed draws, depth, all three blend modes, and the `RG32Uint` pick target. It respects default and compatibility-mode WebGPU limits and collects asynchronous shader, pipeline, and submit errors in `device_errors()`. The browser renderer refuses device tensors, imported GPU memory, and embed canvases (`web/wasm/README.md`). Caliper App screens also render through ImGui with no direct calls to a graphics backend.

## Pixel-Space Contract

Instruments written in C++ never call graphics backends directly. They describe UI layouts through ImGui and hand tensors to [`caliper.tensor_bridge.v1`](services/caliper-tensor-bridge-v1.md). That service isolates every platform difference across Metal, Vulkan, and CPU staging. Metal and Vulkan run device compute or blit passes, while CPU tensors and non-device renderers use CPU staging. As a result, one instrument binary executes identical code across all backends.

## Windows Update Ladder

The Windows Vulkan backend tests three rungs for each device-resident CUDA tensor and executes the first rung that accepts it. `HostRenderer::last_device_path()` reports the selected rung.

1. **Direct** (`direct-cmap` for `f32`, `direct-blit` for `u8`): A CUDA kernel on the producer stream writes the Vulkan image in place. This rung uses zero copies and no Vulkan compute pass.
2. **Buffer** (`compute` or `blit`): A VRAM copy transfers the tensor into a buffer shared with Vulkan, and a Vulkan pass populates the image. This rung handles offscreen canvases and tensors that the direct path refuses.
3. **CPU Staging:** The bridge converts the tensor on the CPU and uploads `RGBA8` bytes. This final rung also serves every CPU-resident tensor.

Every rung produces output byte-identical to the CPU reference. When a rung cannot run, the backend steps down to the next rung and logs the reason at startup ([Design Decisions](../introduction/architecture.md#design-decisions)).

## One-Way Data Flow

Data flows strictly from tensors to pixels to ImGui ([Design Decisions](../introduction/architecture.md#design-decisions)). Caliper provides no render-to-tensor interface, performs no hot-path readback, and allows no custom shader injection from C++ instruments. `HostRenderer::debug_readback_rgba8()` exists strictly for test verification. Model loops always read their own tensors and never read renderer outputs.

Three tasks belong inside the instrument rather than the renderer of Caliper App:

- **Static Assets:** The instrument parses CAD, OBJ, or glTF files and fills vertex and index tensors, while the app never handles asset formats.
- **Picking and Selection Math:** Custom C++ instruments cast rays against their own tensors instead of host geometry queries.
- **Annotations and Overlays:** ImGui draws labels and heads-up displays directly over the view image.

## Copy Counters and Frame Statistics

Caliper App counts every copy of tensor or geometry data along the display path, and the Metal renderer records optional frame and GPU durations. These counters verify that zero-copy routes remain at zero copies and that renderer edits keep GPU times bounded.

Copies include host-to-GPU uploads (staged CPU textures, native or browser CPU point imports, and browser host colormaps) and host staging copies. They also include VRAM-to-VRAM copies (the Windows Vulkan buffer rung), network snapshot slot copies, series or histogram apply copies, and payload readbacks. An update pass that turns a payload into pixels is not a copy ([Zero-Copy Tensors](../python/zero-copy-tensors.md#terms)). Examples include a colormap dispatch, an `RGBA8` blit into a texture, or a draw pass. Colormap lookup tables do not count as tensor data.

`HostRenderer::copy_count()` tracks total copies and bytes, while the core tracks per-view and per-frame counts. Counters stay enabled at all times and cost two integer additions per copy (zero on zero-copy routes). Counts belong to the process that renders. A Caliper Python producer takes one snapshot into its slot ([Live Streaming](../python/live-streaming.md#snapshot)), and the viewer reads that slot in place. Thus a shared-memory or in-process heatmap counts zero copies in the viewer.

| Route | Copies per Update | Bytes |
|---|---|---|
| MPS tensor, imported allocation, shared-memory slot, in-process window slot | 0 | 0 |
| Points from an `MTLBuffer` (across repeated redraws) | 0 | 0 |
| CPU tensor to a heatmap or image view (`caliper_core_view_tensor` or bridge texture) | 1 | `width * height * 4` |
| CPU points payload (layer copy at import, native or browser) | 1 per buffer | `N * 12`, plus `N * 4` for values |
| Browser heatmap (`tex_update_mapped_from_host`) | 1 | `width * height * 4` |
| Network snapshot (`caliper_core_live_attach_url`) | 1 into its slot | Payload and values |
| Series and histogram values | 1 at apply (network adds received values) | Values |
| Vulkan buffer rung | 1 inside VRAM | Tensor bytes |

When `CALIPER_METAL_STATS` is set, the Metal renderer records frame intervals, GPU durations (`GPUStartTime` to `GPUEndTime`), and update counts per path. GPU durations cover texture updates, view draws (`HostRenderer::note_draw_gpu_ms`), and frame passes. Without that variable, the renderer adds no completion handlers and records zero samples. At shutdown it prints one nearest-rank percentile summary beside its copy count, in the same format as `CALIPER_VULKAN_STATS`:

```text
[metal] stats: 364 frames, ms p50 20.10 p99 21.21 max 348.49; updates compute 2 compute-imported 478;
gpu ms update p50 0.014 p99 0.114 max 0.270 (480), view draw p50 0.119 p99 0.390 max 0.528 (239),
frame p50 0.116 p99 0.472 max 0.924 (364); copies 224 (344024 bytes)
```

The first frame usually sets `max` because pipeline compilation runs there. Caliper Viewer (`caliper-viewer --stats`) enables Metal statistics and prints a summary line every 2 s. That line reports window copy counts, frame percentiles, GPU percentiles (`gpu_update_ms_p50`, `gpu_draw_ms_p50`, `gpu_frame_ms_p50` with `p99` and `_n`), per-path `upd_<path>` counts, `now_ns`, and per-view copies. In Caliper Python, `view_info` and `live_view_info` return `copies`, `copy_bytes`, `last_copies`, and `last_copy_bytes`. `frame_stats(reset)` returns core frame and GPU statistics, and benchmarks in `python/bench/` report these metrics on every row (`python/bench/README.md`).

## Metal Queue Commit Ordering

The Metal renderer submits tensor updates and frame draws to one `MTLCommandQueue`. Because Metal starts command buffers on a single queue in commit order, the queue solves three synchronization problems automatically:

- **Draw After Update:** The instrument commits each tensor update during `frame()`, before Caliper App commits the frame command buffer. Thus the frame samples finished texels with no extra barrier.
- **Resource Lifetime:** Each command buffer retains referenced Metal resources until completion, thus a released buffer or texture stays alive while in flight.
- **Rapid Re-Update:** Successive updates to one texture commit as ordered command buffers on the same queue and execute serially.

As a result, the Metal renderer needs no per-texture sync objects, no back-pressure waits, and no wait queue. `MTLSharedEvent` appears only across a second queue when stream-ordered producer handoff runs ([Zero-Copy Tensors](../python/zero-copy-tensors.md#sync-ladder)). Other CPU waits occur only in readbacks, offscreen canvases, and rare fallbacks rather than the update path.
