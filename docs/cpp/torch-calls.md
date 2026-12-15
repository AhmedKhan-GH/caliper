---
kind: reference
figure: none
---

# LibTorch Adapter Calls

`<caliper/torch.hpp>` is a header-only adapter included in `Caliper::Caliper` for projects that link LibTorch. It converts `torch::Tensor` values into `caliper::TensorView`, adds typed view overloads, and provides one-line model instrumentation through `caliper::watch()`.

## Tensor Conversion

```cpp
TensorView from_torch(const torch::Tensor& input);
```

Detaches `input` and wraps its storage with zero host copy on CPU, MPS, and CUDA. Throws `std::invalid_argument` if `input.defined()` is `false`.

| LibTorch Scalar Type | Mapped `caliper::DType` | Conversion |
|---|---|---|
| `Float`, `Half`, `BFloat16` | `F32`, `F16`, `BF16` | Direct zero-copy map |
| `Long`, `Int`, `Byte`, `UInt16`, `UInt32` | `I64`, `I32`, `U8`, `U16`, `U32` | Direct zero-copy map |
| Other float types (such as `Double`) | `F32` | Cast on source device via `to(torch::kFloat32)` |
| `Bool` | `U8` | Cast on source device via `to(torch::kUInt8)` |
| Other integer types (such as `Int16`) | `I32` | Cast on source device via `to(torch::kInt32)` |

On CPU, `from_torch()` wraps `data_ptr()` and retains a `std::shared_ptr<torch::Tensor>` owner. On Apple MPS, it makes non-contiguous tensors contiguous on the GPU, wraps `storage().data()` as `id<MTLBuffer>` with `storage_offset() * dtype_size(dt)`, and attaches a lazy `to_cpu` callback. On CUDA, it stores `data_ptr()` in `native_handle` and attaches the same lazy `to_cpu` callback.

## LibTorch View Overloads

`<caliper/torch.hpp>` provides `torch::Tensor` overloads for both an explicit `Session&` and `default_session()`:

```cpp
bool show(Session& s, const torch::Tensor& tensor, const std::string& name, const ShowOptions& opts = {});
bool show(const torch::Tensor& tensor, const std::string& name, const ShowOptions& opts = {});

bool points(Session& s, const torch::Tensor& xyz, const std::string& name, const PointsOptions& opts = {});
bool points(const torch::Tensor& xyz, const std::string& name, const PointsOptions& opts = {});
bool points(Session& s, const torch::Tensor& xyz, const torch::Tensor& aux_or_labels,
            const std::string& name, const PointsOptions& opts = {});
bool points(const torch::Tensor& xyz, const torch::Tensor& aux_or_labels,
            const std::string& name, const PointsOptions& opts = {});

bool series(Session& s, const torch::Tensor& values, const std::string& name, const SeriesOptions& opts = {});
bool series(const torch::Tensor& values, const std::string& name, const SeriesOptions& opts = {});

bool histogram(Session& s, const torch::Tensor& values, const std::string& name, const HistogramOptions& opts = {});
bool histogram(const torch::Tensor& values, const std::string& name, const HistogramOptions& opts = {});

bool audio(Session& s, const std::string& name, const torch::Tensor& samples, int sample_rate,
           const AudioOptions& opts = {});
bool audio(const std::string& name, const torch::Tensor& samples, int sample_rate,
           const AudioOptions& opts = {});

void publish(Session& s, const std::string& name, const torch::Tensor& tensor);
void publish(const std::string& name, const torch::Tensor& tensor);
```

Each view overload converts tensor arguments through `from_torch()` and forwards to the same-name `Session` method. The `audio()` overloads check tensor metadata and return `false` before device synchronization or host copy when audio is off on the session.

For [Linux CUDA snapshots](zero-copy-tensors.md#linux-cuda-snapshots), call the view on the stream that writes the source. If another stream supplies data or labels, order that work before the call. Order subsequent changes after the call on the same stream. Both default and explicit streams work. Keep external streams valid until their work completes. A view call that writes a CUDA slot rejects CUDA graph capture because a replay can outlive the slot. `from_torch()` and `publish()` accept a tensor during capture.

For a CUDA slot, the adapter keeps an immutable device copy for a late network subscriber. A new subscription can select different axes from that observation. A subscription that is active during the call reads that copy on the caller thread. A subscription that arrives later receives its first snapshot after the GPU completes the copy, and the session continues to handle controls in the meantime. An idle network incurs no host copy for a direct snapshot. The adapter also records the caller stream on the source allocation, and thus a later `resize_()` of the source cannot change the snapshot. The device copy adds storage for the source and any device labels. Every other call copies the tensor to host memory on the caller thread before it returns.

## `watch` and `WatchOptions`

```cpp
WatchHandle watch(torch::nn::Module& model, const WatchOptions& opts = {});
WatchHandle watch(torch::nn::Module& model, torch::optim::Optimizer& optimizer,
                  const WatchOptions& opts = {});

template <typename ModuleT>
WatchHandle watch(const std::shared_ptr<ModuleT>& model, const WatchOptions& opts = {});
template <typename ModuleT>
WatchHandle watch(const std::shared_ptr<ModuleT>& model, torch::optim::Optimizer& optimizer,
                  const WatchOptions& opts = {});
```

Throws `std::invalid_argument` if `opts.every < 1` or if a `std::shared_ptr` model is null.

| Field in `WatchOptions` | Type | Default | Purpose |
|---|---|---|---|
| `activations` | `bool` | `true` | Emit `<module>.act` forward activation views and publications |
| `gradients` | `bool` | `false` | Emit `<module>.<param>.grad` (`rdbu`) views for 2-D+ parameters |
| `every` | `int` | `1` | Sample one of every `every` forward invocations per module |
| `include` | `std::vector<std::string>` | empty | Glob patterns (`*`, `?`) that select modules (empty selects all leaves) |
| `rate_hz` | `std::optional<double>` | unset | Rate limit applied to watch views and grouped offers |
| `groups` | `bool` | `true` | Register grouped `weights`, `activations`, and `gradients` offers (up to 64 sources each) |
| `group_prefix` | `std::string` | empty | Optional prefix prepended with `.` to grouped view names |
| `scene` | `bool` | `true` | Publish the `model` 3-D module-box scene when an optimizer is attached |
| `session` | `Session*` | `nullptr` | Target session (`nullptr` uses `default_session()`) |
| `serve_options` | `std::optional<ServeOptions>` | unset | Optional `ServeOptions` passed when `watch()` calls `serve()` |

## Optimizer Watch Contract

When you pass an optimizer, `watch()` enables GPU programs and registers `torch::mps::commit()` on macOS. It registers the `lr` parameter and `model` scene, then calls `serve()` when no server or hub link is active. When group 0 has a positive finite rate, it registers a log-scale `lr` parameter over `[start_lr / 1000, max(start_lr * 10, 2.0)]`.

At the end of `backward()`, an autograd callback publishes the `loss` series and calls `Session::step()`. It then scales every optimizer group if `lr` changed and publishes the `lr` series. When watched, it also updates `model` 3-D box colors at up to 10 Hz. Do not call `Session::step()` manually alongside an optimizer watch.

## `WatchHandle`

`WatchHandle` is move-only RAII whose destructor calls `remove()`. The `remove()` method detaches ATen observers and gradient hooks, then drains active callbacks safely. It also removes `lr`, deletes watch views, groups, `loss`, and `model`, and unpublishes all `live:<name>` tensors.

| Method on `WatchHandle` | Return Type | Purpose |
|---|---|---|
| `remove()` | `void` | Stops all hooks and cleans up watch views and publications |
| `active()` | `bool` | `true` while hooks remain installed |
| `modules()` | `std::vector<std::string>` | Watched module labels |
| `views()` | `std::vector<std::string>` | Registered per-module view names |
| `groups()` | `std::vector<std::string>` | Registered grouped offer names |
| `operator bool()` | `bool` | Equivalent to `active()` |
