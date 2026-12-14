# Torch per Platform

On macOS and Windows, a training tensor reaches Caliper App without a copy through the CPU. Six steps make up that native bridge path, and the table compares both platforms. Instrument code stays the same on both platforms, and only the layers underneath differ. On Linux, Caliper streams CUDA tensors over Caliper Net instead of native desktop rendering, as [Linux CUDA Streaming](#linux-cuda-streaming) explains.

| Step | macOS · Metal | Windows · Vulkan + CUDA |
|---|---|---|
| `torch::Device` | `torch::kMPS` | `torch::kCUDA` |
| `at::Tensor` | storage in an `id<MTLBuffer>` | storage in CUDA device memory |
| `adapters::to_tensor` | `CaliperTensor` on `CALIPER_DEV_METAL` | `CaliperTensor` on `CALIPER_DEV_CUDA` |
| `adapters::stream_to_tensor` | ordered after the producer's MPS command queue | ordered after the producer's CUDA stream |
| `ExportablePool::to_bridge` | the tensor's `MTLBuffer`, imported once | a `cuMemCreate` block, imported into Vulkan |
| `Bridge::texture_from_tensor_mapped` | a Metal texture | a Vulkan image |

## Step Details

1. **`torch::Device`: where the tensor is created.** Training must run on the GPU that Caliper App draws with. Otherwise
   nothing on the GPU is available to share. [`caliper::Device::query`](services/caliper-device-v1.md) reports which GPU
   that is.
2. **`at::Tensor`: the memory that holds the data.** On macOS this is a Metal buffer in memory that the CPU and GPU
   share. On Windows it is CUDA memory on the graphics card.
3. **`adapters::to_tensor`: how Caliper refers to that memory without a copy.** It wraps the existing buffer in a
   [`CaliperTensor`](tensor-and-arrow-headers.md#tensor-header) that holds the location, type and shape of the data.
4. **`adapters::stream_to_tensor`: when it is safe to read.** The GPU runs torch work asynchronously, so an early read
   draws a half-written tensor. This step waits on torch's own MPS command queue or CUDA stream, not on the whole GPU.
   See [Adapters (torch)](adapters.md).
5. **`ExportablePool::to_bridge`: how the memory crosses from torch to the graphics side.** On macOS, Metal uses the
   buffer of torch directly. On Windows, the memory is allocated in a shareable form and imported into Vulkan once.
6. **`Bridge::texture_from_tensor_mapped`: what is drawn.** The GPU colormaps the tensor into a Metal texture or a
   Vulkan image. See [caliper.tensor_bridge.v1](services/caliper-tensor-bridge-v1.md).

Most instruments call steps 1, 3 and 6 directly, and Caliper SDK performs steps 4 and 5. [MNIST Example](mnist-example.md) (`examples/mnist/`) uses these calls.

## Windows Memory Sharing

An instrument chooses one of two routes from a CUDA tensor to a Vulkan image for each tensor. Both routes use step 5.

- **An arbitrary tensor.** Any contiguous CUDA tensor from the default allocator of torch goes through
  `Bridge::texture_from_tensor_mapped` and `update_texture`. Caliper App loads a CUDA kernel into the context of torch.
  The kernel reads the tensor in place and writes the Vulkan image, so nothing is copied and the instrument does not change.
  If the kernel path refuses the tensor, the app copies it inside VRAM. If that also fails, the app stages it on the
  CPU. See [Platform and Memory](../development/platform-and-memory.md#windows-vulkan-and-cuda-interoperability).
- **The exportable pool.** Tensors from an `ExportablePool` live in `cuMemCreate` blocks with shareable handles. The
  app imports a block once. Later updates address the tensor as an allocation id and a byte offset.

On macOS, neither route needs an allocator change because the storage of an MPS tensor is already an `MTLBuffer`.
`ExportablePool` on MPS imports the own buffer of the tensor in the same process.

`alloc_shared` also differs between the platforms. On Windows it returns a device-backed tensor, so CUDA kernels write
the memory of the texture in place. On macOS it returns a CPU vector in unified memory. CPU writers use it without a
copy, but a device writer goes through the normal update path. See
[caliper.tensor_bridge.v1](services/caliper-tensor-bridge-v1.md#alloc_shared).

## Linux CUDA Streaming

Linux supports headless streams for CUDA training in Caliper Py and Caliper C++. The Python 3.12 wheel for Linux `aarch64` ships `caliper._netio` as its native extension. CMake builds the headless shared library `libcaliper_cpp.so` and resolves `CALIPER_WITH_TORCH` through `CALIPER_TORCH_DIR`. Linux builds use the prefix of the installed PyTorch wheel with no hardcoded SM pins. NVIDIA GB10 verification covers Python 3.12 with PyTorch `2.15.0+cu132` and `torchvision` `0.29.1+cu132` ([Linux Training Build](../development/setup-and-build.md#linux-training-build)).

In Caliper Py, `python/caliper/_convert.py` detaches CUDA tensors before data views and wire encoding. It copies each CUDA tensor and its same-device point labels to the CPU for host snapshot buffers. Caliper C++ wraps CUDA tensors in `caliper::TensorView` and copies them to host buffers when a viewer subscribes. Native desktop windows, `Caliper::Embed`, `caliper._producer`, and `libcaliper_producer.dylib` do not run on Linux. Attach from Caliper App on macOS or a browser over SSH port forwarding instead ([Network Streaming](../python/network-streaming.md)).

Linux queries CUDA devices without a CUDA context through `libcuda.so.1` (`src/host/renderer/cuda_driver.h`). The probe reads `integrated`, `pageable_memory_access`, and `uses_host_page_tables` to distinguish unified memory from discrete VRAM. On an integrated GPU such as NVIDIA GB10, `MemoryGuard` and `MachineBudget` enforce one shared RAM budget. That budget caps combined process and CUDA allocations at 80 percent of physical RAM after cgroup `memory.max`. Both components also monitor Linux PSI pressure and cgroup events to shrink caches or trigger `CleanStop` ([Interpretability Memory Budgets](../development/platform-and-memory.md#interpretability-memory-budgets)).

## `ExportablePool` Opt-In

An instrument opts in after Caliper App grants `CALIPER_BRIDGE_CAP_IMPORT_ALLOC`. Follow these rules to keep the opt-in safe:

1. **Check `ok()`.** Construction fails quietly when CUDA, the driver or a driver symbol is missing, and `ok()` is then
   `false`. The class compiles on every platform. Where the pool cannot be backed, `use()` does nothing and `to_bridge`
   always declines. Construct the pool once, on the worker. Construction also initializes the CUDA allocator of torch,
   which must exist before a pool scope begins.
2. **Allocate once, inside `pool.use()`, on the worker.** `use()` returns a scope, and tensors allocated while it is
   alive land in the pool. Allocate persistent slot tensors in one scope and write into them in place afterward. Then
   the app imports each block once and sees a stable address.
3. **Call `to_bridge` on the frame thread only.** It imports the block of the tensor on first use and caches the import.
   It also releases imports that frees on other threads queued. The destructor of the pool does the same release, so
   destroy the pool on the frame thread.
4. **Keep offsets 512-byte aligned.** Tensors from the allocator of torch already are. The f32 update path needs an
   offset that is a multiple of the storage-buffer offset alignment of the device. The u8 path needs a multiple of
   four. A misaligned offset returns `false`.
5. **Fall back on any miss.** `to_bridge` returns `std::nullopt` for a tensor that is not pool-backed, for a freed
   block, and for an import that the app declined. It remembers a declined block. The update calls return `false` for an
   out-of-bounds window or a released allocation. In each case, use the ordinary `update_texture` or the CPU fallback.
6. **Keep the bytes still.** Caliper App reads an imported tensor in place. Do not rewrite it until the next update of its
   texture. Drain the device before you publish a slot. Write the slot that is neither published nor displayed.
7. **On macOS, keep the tensor alive.** The MPS variant requires a contiguous MPS tensor, and the tensor must outlive
   its import. Otherwise the allocator of torch can give the same buffer to an unrelated tensor while the app still
   draws from it. Persistent slot tensors satisfy this rule.
