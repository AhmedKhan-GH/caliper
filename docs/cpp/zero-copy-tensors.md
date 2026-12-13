---
kind: concept
---

# Zero-Copy Tensors

Caliper C++ describes host and device buffers through `caliper::TensorView`. Programs thus avoid unnecessary copies when they publish GPU tensors. A `TensorView` carries shape, element strides, dtype, device, optional shared ownership, and an optional lazy CPU callback.

```mermaid
flowchart LR
    tensor["CPU Buffer, MTLBuffer, or torch::Tensor"] -->|wrap without copy| view["caliper::TensorView"]
    view -->|publish live:name| prog["GPU Derive Program (Zero-Copy Metal)"]
    view -->|Caliper::Embed view_tensor| gpu["Metal Texture Pass (Zero-Copy)"]
    view -->|network or shm snapshot| stage["Lazy to_cpu() or Buffer Read"]
```

Preserved device handles let GPU programs and `Caliper::Embed` read Metal buffers directly with no host copy.

## Tensor View Descriptors

`TensorView` is a plain C++17 value struct declared in `<caliper/caliper.hpp>`. It supports eight element types (`F32`, `F16`, `BF16`, `I64`, `I32`, `U8`, `U16`, `U32`) and three device kinds (`CPU`, `Metal`, `CUDA`).

Three static factories cover common layouts:

- **`TensorView::from_cpu`:** Wraps a host pointer, dtype, shape, optional element strides, and an optional `std::shared_ptr<const void>` owner.
- **`TensorView::from_metal`:** Wraps an `id<MTLBuffer>` as `void*`, a byte offset, dtype, shape, strides, an optional owner, and a lazy `to_cpu` callback.
- **`TensorView::from_vector`:** Wraps `std::vector<float>`, `std::vector<int32_t>`, or `std::vector<uint8_t>` with an optional explicit shape.

An empty `strides` vector means C-contiguous layout. Set `owner` whenever a tensor view must outlive a stack frame, such as inside `publish()` or a deferred getter callback.

## Metal Buffer Handoff

On Apple silicon, unified memory places CPU and GPU storage in one physical pool. `TensorView::from_metal()` records the `MTLBuffer` pointer in `native_handle` and the sub-buffer byte offset in `byte_offset` without a single byte copy.

Two consumers read that Metal handle directly on the GPU:

- **Embedded views:** `caliper::embed::Core::view_tensor()` and `show_heatmap()` pass `native_handle` and `byte_offset` straight into `CaliperTensor` for in-place Metal texture conversion.
- **GPU derive programs:** `Session::publish(name, view)` exposes the buffer to sandboxed Metal compute kernels as `live:<name>` read-only storage.

When a network subscription or local shared-memory snapshot needs host bytes from a Metal or CUDA `TensorView`, `libcaliper_cpp` invokes `to_cpu()` lazily. On macOS, if `libcaliper_producer.dylib` is already loaded and `to_cpu` is empty, `libcaliper_cpp` reads shared `MTLBuffer` contents directly through the producer helper.

## Linux CUDA Snapshots

Use the [LibTorch adapter](torch-calls.md) with a [local session](live-streaming.md#local-shared-memory). On Linux, the sender checks both CUDA pageable memory attributes on the tensor device. The GPU must support pageable memory access through the host page tables. Keep the discovery file enabled. A CUDA reader checks that file against the live producer. A token alone permits CPU access.

The POSIX client reserves space before it maps a segment. The CPU touches each data page once. LibTorch imports the payload, labels and statistics as CUDA tensors through DLPack. These tensors use the mapped addresses directly. The model keeps its own storage. A GPU copy into a snapshot slot can appear as a transfer to pageable memory in a trace.

Use plain heatmaps or named tiles that fit the data view budget. For example, the MNIST trainer tiles `conv1.filters` by filter and `conv1.act` by channel. Empty tiles contain NaN. Points accept two or three coordinates and optional labels. LibTorch labels on the point device stay on the device. The caller thread copies other labels to a private host copy, and the sender uploads that copy. The sender appends a zero Z coordinate to two-dimensional points. Histograms support automatic bounds or two fixed bounds. The GPU excludes nonfinite samples from ranges and bin counts.

Images, indexing, reductions, adaptive pooling and histograms with one fixed bound use the host transform. A series uses the single CPU ring. A CUDA series value requires a host copy. GPU programs and the embedded display have separate paths.

The host route applies without a local session, on a device without either attribute and in a session without a discovery file. That route copies the tensor on the caller thread, as on other platforms. A busy ring skips the CUDA snapshot and starts no GPU work. If the session has a network transport, that call copies the tensor on the caller thread for its network data. A raw CUDA pointer supplies no stream information. Generic views and older LibTorch versions without the capture query use the existing host callback.

## LibTorch Conversion

The header-only adapter `<caliper/torch.hpp>` provides `caliper::from_torch(const torch::Tensor&)`. It detaches the tensor, maps native dtypes directly, and casts unsupported dtypes (`float64` to `F32`, `bool` to `U8`, other integers to `I32`).

| Input Device | Copy at Conversion | Ownership and Host Copy |
|---|---|---|
| CPU | Zero bytes | Wraps `data_ptr()` and retains a `std::shared_ptr<torch::Tensor>` owner |
| MPS (Apple Metal) | Zero bytes when contiguous | Wraps `storage().data()` as `MTLBuffer` with `storage_offset()` byte offset and attaches lazy `to_cpu` |
| CUDA | Zero host bytes | Retains the device tensor for direct Linux snapshots and provides lazy host access |

For non-contiguous MPS tensors, `from_torch()` calls `.contiguous()` once on the GPU before it reads `storage().data()`. It never calls `.cpu()` or `.item()` during conversion.

## Lazy GPU Derive Programs

A program publishes named tensors with `session.publish("fc1.weight", view)` and removes them with `session.unpublish("fc1.weight")`. When a viewer sends `PROGRAM` over the Caliper Net wire protocol 3.2, `libcaliper_cpp` loads `libcaliper_producer.dylib` and compiles the passes ([GPU Programs](../agents/gpu-programs.md)).

At each `session.step()` checkpoint, the program manager invokes the optional callback from `session.set_pre_program_sync(fn)` before it runs due GPU passes. When you link LibTorch on macOS, `caliper::watch(model, optimizer)` installs `torch::mps::commit()`. Metal thus sees finished model writes before derive shaders execute.

The producer imports each published Metal buffer read-only in place and never copies model tensors into a second buffer. If a published tensor reallocates or changes offset, the program manager rebinds the new handle automatically at the next step.
