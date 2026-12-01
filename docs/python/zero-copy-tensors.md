# Zero-Copy Tensors

A tensor moves from a training step to pixels on screen without a CPU round trip. The renderer seam is in [Rendering](../instruments/rendering.md), and Windows interop internals are in [Platform and Memory](../development/platform-and-memory.md#windows-vulkan-and-cuda-interoperability).

```mermaid
flowchart LR
    step["Training Step"] -->|fills CaliperTensor| bridge["tensor_bridge.v1"]
    bridge -->|GPU pass, no host copy| texture["Texture"]
    texture -->|ImGui::Image| screen["Screen"]
```

An Instrument hands a tensor descriptor to the bridge, and a GPU pass turns that buffer into a texture that the frame thread draws.

## Terms

Caliper App reports zero-copy only when a zero-copy path drew that frame ([Design Decisions](../introduction/architecture.md#design-decisions)). Two phrases carry strict, distinct meanings:

- **Zero-copy:** The tensor bytes do not copy into host memory and do not copy to a second GPU buffer. A GPU conversion pass, such as a colormap dispatch or buffer-to-texture write, transforms data into pixels and does not count as a copy.
- **GPU-resident, no CPU staging:** The bytes never reach host memory, but the GPU copies them at least once inside VRAM.

Status lines in Instruments and host logs follow this exact terminology. An Instrument displays "zero-copy" only when the zero-copy route executed on the current frame.

## Tensor Texture Paths

An Instrument never calls a graphics backend directly. It fills a C `CaliperTensor` struct whose `device` field names the byte location, and passes it to [`tensor_bridge.v1`](../instruments/services/caliper-tensor-bridge-v1.md). Caliper App turns the tensor into a texture through its native backend and returns an `ImTextureID` for `ImGui::Image`. Instrument ABI never mentions Metal or Vulkan.

### Apple Silicon

Apple Silicon uses unified memory, where CPU and GPU share one physical RAM pool. A PyTorch MPS tensor already backs its storage with an `MTLBuffer` that Metal can sample directly. No separate VRAM exists to copy out of, so handoff is a validated pointer cast:

1. Training kernels write into the tensor storage buffer.
2. The adapter verifies that the tensor is contiguous and has `storage_offset() == 0`. Because the base contract carries no offset field, the adapter rejects unaligned views.
3. The bridge casts the handle to `id<MTLBuffer>` with zero bytes moved.
4. A GPU pass reads the buffer in place and writes the `MTLTexture` through a colormap compute kernel for `float32` or a blit for `uint8`.
5. The frame thread draws that texture with `ImGui::Image` in the same frame.

<video autoplay muted loop playsinline width="1600" height="900" style="width: 100%; height: auto;" poster="../../assets/animations/zero-copy-handoff.png" aria-label="Measured stages of one MPS tensor from PyTorch to Caliper's renderer on Apple silicon">
  <source src="../../assets/animations/zero-copy-handoff.webm" type="video/webm">
  <source src="../../assets/animations/zero-copy-handoff.mp4" type="video/mp4">
</video>

The animation shows these steps as `docs/assets/animations/zero-copy-handoff/record.py` measured them on an Apple M5 Max with PyTorch 2.15.0. After each training step of the PyTorch MNIST model on MPS, the Caliper Embed view call imports the `MTLBuffer` of `fc1.weight` as an [imported allocation](#imported-allocations). Over 400 frames, the median training step takes 1.68 ms on the GPU. The handoff takes 22.2 µs on the CPU, from the DLPack export to the commit of the colormap pass. Then the colormap pass takes 9.6 µs and the frame pass takes 27.0 µs on the GPU, and the renderer counts 0 copies. CUDA and Vulkan paths get figures when someone traces them on real hardware.

### Windows NVIDIA Path

A discrete GPU separates VRAM from host RAM across PCIe. Zero-copy on Windows requires the data to remain in VRAM while CUDA and Vulkan access the same allocation.

PyTorch's default caching allocator does not create exportable allocations, so Vulkan cannot import an arbitrary PyTorch tensor. Instead, a CUDA kernel in PyTorch's primary context reads the tensor device pointer and writes directly into an exportable Vulkan image that Caliper allocates. Update rungs and timeline semaphore synchronization are documented in [Platform and Memory](../development/platform-and-memory.md#windows-vulkan-and-cuda-interoperability).

Caliper App needs no CUDA toolkit install. It loads the CUDA driver interface dynamically from `nvcuda.dll`, and the GPU driver supplies the Vulkan loader.

### CPU Tensors

For any CPU tensor, the bridge stages pixels through host memory. It applies the colormap on the CPU into an RGBA scratch buffer and uploads that buffer once. Instrument ABI, texture behavior, and visual output match GPU paths with one added staging upload. Windows uses this path when Vulkan initializes without CUDA interop pairing. When neither Metal nor Vulkan can initialize, Caliper refuses to start and prints the cause rather than falling back to software rendering ([No Fallback Renderer](../instruments/rendering.md#no-fallback-renderer)).

## Data Crossings per Path

| Path | Host Copies | GPU Copies | Conversion Work |
|---|---|---|---|
| Metal, any MPS tensor | 0 | 0 | Compute pass (`f32` colormap) or blit (`u8`) reads buffer in place |
| Metal, imported allocation | 0 | 0 | Pass reads imported `MTLBuffer` at a byte offset |
| Vulkan with CUDA, direct path | 0 | 0 | CUDA kernel reads tensor in place and writes Vulkan image |
| Vulkan with CUDA, buffer path | 0 | 1 | Copy into shared buffer, then Vulkan pass (fallback and offscreen canvas) |
| Vulkan with CUDA, `alloc_shared` | 0 | 0 | Instrument kernels write texture buffer directly, then Vulkan converts |
| Vulkan with CUDA, exportable pool | 0 | 0 | Bridge imports pool block once and reads at a byte offset |
| Any CPU tensor | 1 (staging) | 0 | Bridge colormaps on CPU and uploads once |

`alloc_shared` behaves differently on each platform. On Vulkan it yields a device-backed tensor that CUDA kernels write in place. On Metal it returns a CPU vector in unified memory, which is zero-copy for CPU writers while GPU writers use the standard MPS path.

## Sync Ladder

The sync ladder defines when the renderer can safely read tensor bytes. Two rungs negotiate at run time when the Instrument queries bridge capabilities:

```cpp
uint32_t caps = bridge.caps();                          // caliper.tensor_bridge.v1_1
auto ct = caliper::adapters::stream_to_tensor(t, caps);
```

- **Drain (`stream == NULL`):** The adapter drains the producer device with `torch::mps::synchronize()` or `torch::cuda::synchronize()` before handoff. The renderer reads the tensor immediately at the cost of a full-device barrier. `synced_to_tensor` always drains, and `stream_to_tensor` falls back to drain when capability bit 0 is absent.
- **Stream-ordered (`CALIPER_BRIDGE_CAP_STREAM_ORDERED`):** No CPU drain runs. The adapter sets `CaliperTensor.stream` to the producer's `MTLCommandQueue*` on MPS or `CUstream` on CUDA. The renderer orders GPU reads after producer kernels with an `MTLSharedEvent` on Metal or a shared timeline semaphore on Vulkan with CUDA. The CPU never waits on the hot path.

Metal always grants the stream-ordered rung. Vulkan grants it when the GPU driver exports timeline semaphores, and adapters drain otherwise.

PyTorch's public MPS stream functions are not thread-safe, and concurrent handoff during kernel encoding can corrupt command buffers. Both MPS rungs thus run inside a single serialized block on PyTorch's stream dispatch queue, and custom MPS adapters must follow the same rule. CUDA driver calls are thread-safe by contract and need no extra serialization.

A `NULL` stream on CUDA still forms a valid handoff because `CUDAStream::stream()` returns `nullptr` for the legacy default stream. The renderer orders against that default stream. Pin a non-default CUDA pool stream to test explicit stream channels.

### Stream-Ordered Rung Benefits

The stream-ordered rung does not speed up a training loop that already synchronizes every step, such as a loop with `loss.item()`. Its primary gain is that the frame thread stops stalling on the training queue.

Two practices keep frame times smooth. Keep I/O off the frame thread, because Caliper App forbids blocking I/O there ([Frame Loop](../introduction/architecture.md#frame-loop)). Create each texture once and reuse it with `update_texture`, because updates cost far less than allocations.

## Imported Allocations

An imported allocation lets an Instrument export a device memory block once and lets Caliper App import it once. Subsequent texture updates address sub-tensors by allocation ID plus byte offset through [`caliper.tensor_bridge.v1_2`](../instruments/services/caliper-tensor-bridge-v1.md). This mechanism is opt-in per allocation.

On Windows, an Instrument allocates CUDA tensors from `caliper::adapters::ExportablePool`, a PyTorch `MemPool` backed by `cuMemCreate` shareable handles. Caliper App imports each block into Vulkan on first use, and `update_texture_from_alloc` runs the colormap or blit pass directly at the tensor byte offset. Tensors from PyTorch's default allocator remain unshareable and take the standard update path.

On Metal, handle kind `CALIPER_ALLOC_HANDLE_MTLBUFFER` passes an in-process `id<MTLBuffer>` directly with no OS handle export. The renderer retains a strong reference, verifies device ownership, and rejects undersized buffers. On MPS, `ExportablePool` works with any tensor because `to_bridge` imports the tensor's underlying buffer. Keep the source tensor alive until the import releases. Without a live tensor, the MPS allocator can reuse that buffer while Caliper App draws it.

Any refusal returns `false` so the caller falls back cleanly to a copying path. Refusals cover missing capabilities, rejected imports, misaligned offsets, out-of-bounds windows, and released IDs. Allocation IDs never reuse, and a refusal never corrupts pixels or crashes. Do not overwrite imported bytes until the next texture update completes.

## Derived Graphics

An Instrument can compute derived graphics from live training state directly on the GPU. Dense grids such as heatmaps, feature maps, and attention matrices cross the bridge as textures. Small coordinate arrays plot through ImPlot and ImPlot3D without zero-copy overhead, and tokens or labels draw as styled text. All routes compose inside one panel, while zero-copy handles the heavy tensor payloads.
