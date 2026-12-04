# caliper.tensor_bridge.v1, v1_1 and v1_2

The service ids are `caliper.tensor_bridge.v1`, `caliper.tensor_bridge.v1_1` and `caliper.tensor_bridge.v1_2`. The bridge
turns a `CaliperTensor` into a live texture in the current frame, and the texture stays GPU-resident on the native
backends. Version v1_1 adds stream-ordered handoff, and v1_2 adds imported device allocations.

## `caliper.tensor_bridge.v1` Calls

<!-- c-api calls sdk/include/caliper/services/tensor_bridge_v1.h -->

## Types

<!-- c-api types sdk/include/caliper/services/tensor_bridge_v1.h level=3 -->

## Ids

<!-- c-api ids sdk/include/caliper/services/tensor_bridge_v1.h -->

## Semantics

On the native backends, the device memory of the tensor becomes the texture with no CPU round trip. Instrument ABI never names a graphics backend, so the renderer stays swappable (see [Rendering](../rendering.md)). The cost of each path is in [Zero-Copy Tensors](../../python/zero-copy-tensors.md).

### Acceptance Rules

Caliper App validates every tensor before it becomes a texture. A violation returns `0` or `false` and emits one
`caliper.log.v1` line. The bridge never misinterprets bytes into a wrong texture. The shipped gate accepts two input forms:

- **2-D `(H,W)` `f32`** goes to `texture_from_tensor_mapped`, colormapped through a built-in table that scales
  `[vmin,vmax]` to `[0,1]`.
- **3-D `(H,W,C≤4)` `u8`** goes to `texture_from_tensor` as direct RGBA.

The tensor must also be **contiguous** (row-major, no gaps). Its device must be CPU or the active backend's device, which
is Metal on macOS and CUDA on Windows. The instrument-side [torch adapter](../adapters.md) enforces the mirror of these rules
before the tensor reaches the app. It rejects a bad tensor and never copies it silently.

### Frame Thread Only

Every bridge entry point is frame-thread-only. Unlike [`caliper.metrics.v1`](caliper-metrics-v1.md), which a job thread
may call, the bridge touches renderer state and must be called from the instrument's `frame()`. In the usual pattern the
training worker snapshots weights under a mutex and never calls the bridge. The frame thread reads that snapshot and
does every upload. The frame thread owns the textures and releases them after the job wait and before renderer teardown.

### Per-Backend Behavior

The instrument code is identical on every backend. The place where staging happens differs, and the device-path string that
the renderer reports says which path ran.

| Backend | Path | Staging |
|---|---|---|
| Metal (macOS default) | A device compute pass (f32 with a colormap) or a blit (u8) reads the MPS `MTLBuffer` in place | None |
| Vulkan with CUDA (Windows default) | Tried in order: a CUDA kernel reads the tensor and writes the Vulkan image (`direct-cmap`, `direct-blit`), then a copy into a shared buffer and a Vulkan pass (`compute`, `blit`), then CPU staging | None on the first two rungs, and no in-VRAM copy on the direct rung |
| Any CPU tensor | The bridge converts on the CPU and uploads | The bridge stages, and the instrument never touches a pixel |

The Windows ladder is described in [Platform and Memory](../../development/platform-and-memory.md#windows-vulkan-and-cuda-interoperability).

!!! note "One tensor cannot be both"
    A single tensor is either zero-copy on the device path or staged from the CPU, not both. A bridge whose renderer
    has no device path for the tensor, such as Vulkan without paired CUDA interop, has CPU as its active device, so it
    rejects a device tensor as a foreign device. An ML instrument can hand over the training-device tensor first. If the
    create returns `0`, it relocates the tensor to CPU and the bridge stages it. The instrument does no pixel work on
    either path, because the bridge's accept or reject drives the choice.

### Texture Lifecycle

Create the texture once on the first snapshot and call `update_texture` after that, as [MNIST Example](../mnist-example.md#live-views) does. Do not recreate a texture per
frame, because creating a texture costs far more than updating one.

!!! warning "The range is pinned in v1"
    `update_texture` has no colormap-range channel, so the `[vmin,vmax]` of a colormapped texture is fixed at creation.
    Pin a symmetric RdBu range at the first snapshot. Learned filters still visibly sharpen, because the structure
    changes and not only the scale, and the UI should say so. The bridge does not recreate the texture per snapshot to
    re-range, because that would break create-once.

### `alloc_shared`

`alloc_shared` allocates tensor memory that is the texture's backing store. The instrument wraps `out_tensor->data` (for
example with `torch::from_blob`) and writes into it. The texture sees the result after at most a layout transition.
Free the memory with `free_shared`. The result depends on the backend:

- **Vulkan with CUDA** returns a device-backed tensor on `CALIPER_DEV_CUDA`. The instrument's kernels write the texture's
  memory in place, and the update runs the buffer-to-image pass with no copy.
- **Metal** returns a CPU vector in unified memory. That is zero-copy for CPU writers, but a device writer still goes
  through `update_texture`.
- **Vulkan without paired interop** returns a CPU vector.

### `CaliperTextureId` Lifetime

Caliper App provides the ImGui-compatible handle of each backend. That handle is the `id<MTLTexture>` pointer on Metal and the descriptor set on Vulkan. Free ids from `texture_from_tensor*` with `release_texture`, and ids from `alloc_shared` with `free_shared`.

### Sync Model

v1 is stream-free, so `CaliperTensor.stream` is `NULL`. Correctness on device textures comes from the instrument draining
the device once at the handoff. The instrument calls `torch::mps::synchronize()` or `torch::cuda::synchronize()` through the
adapter's `synced_to_tensor`, and then calls `update_texture`. That drain is a full-device barrier, and v1_1 replaces it
with stream ordering where Caliper App honors it.

When the app vends `caliper.tensor_bridge.v1_1`, the `caps()` query reports what it honors. Metal honors
stream-ordered handoff, and Vulkan honors it when the device exports timeline semaphores. Where the app honors it, the
adapter skips the drain and puts the producer's stream in `CaliperTensor.stream`. Otherwise the v1 drain applies. The
adapter side and the reasons are in [Adapters](../adapters.md) and
[Zero-Copy Tensors](../../python/zero-copy-tensors.md#sync-ladder).

## Additive Revisions

Both revisions extend the bridge under the [growth rules](../../development/compatibility-and-epochs.md#growth-rules).
Each struct keeps the same members in the same order with the same semantics, and new members go at the end. Each
revision adds one capability bit. There is no Instrument ABI epoch bump, and the earlier headers, tables, and ids stay frozen. An
instrument asks Caliper App for each id and calls `caps()`. A missing id or an unset bit means the instrument falls back to the
previous contract, never a crash.

### `caliper.tensor_bridge.v1_1` Handoff

v1_1 adds one query, `caps()`, to the six v1 operations. If Caliper App does not vend this id or leaves bit 0 unset, the v1 contract holds. The adapter drains, and `stream` stays `NULL`.

<!-- c-api calls sdk/include/caliper/services/tensor_bridge_v1_1.h -->

<!-- c-api ids sdk/include/caliper/services/tensor_bridge_v1_1.h -->

### `caliper.tensor_bridge.v1_2` Imported Allocations

v1_2 adds three entry points to the seven v1_1 members. A host without bit 1 keeps the earlier contract.

<!-- c-api calls sdk/include/caliper/services/tensor_bridge_v1_2.h -->

<!-- c-api types sdk/include/caliper/services/tensor_bridge_v1_2.h level=0 -->

<!-- c-api ids sdk/include/caliper/services/tensor_bridge_v1_2.h -->

`CaliperAllocId` is the id that `import_allocation` returns. It reuses the caches, gates and lifecycle of v1_2. The instrument side of an import is [`ExportablePool`](../torch-per-platform.md#exportablepool-opt-in).

## Instrument Process

The instrument host owns the Metal device, command queue, textures, and allocations for all three revisions. Call the bridge on the instrument frame thread. The app receives the completed instrument surface.
