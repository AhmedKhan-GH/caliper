# MNIST Example

The **MNIST Example** (`ai.caliperapp.mnist`) is the canonical ML instrument written in C++ with LibTorch. It runs on Instrument ABI epoch 4 against Caliper SDK (`caliper-sdk` `0.3`) and lives in `examples/mnist/` (also installed under `share/caliper-sdk/examples/mnist/` in Caliper SDK). It trains a convolutional network on a background job while Caliper App draws live curves, textures, histograms, and 3-D embeddings.

```mermaid
flowchart LR
    data["Cached IDX files"] -->|"train_job"| worker["Worker thread (LibTorch)"]
    worker -->|"mutex snapshot"| state["MnistState"]
    state -->|"on_frame"| bridge["tensor_bridge.v1"]
    state -->|"on_frame"| plots["ImPlot and ImPlot3D"]
    bridge -->|"ImGui::Image"| ui["MNIST: Features"]
    plots --> ui
```

For the smallest torch-free instrument, see [Hello World](hello-world.md). The Caliper Python version of this workload lives in `python/caliper/examples/mnist.py` (`python -m caliper.examples.mnist`). The standalone Caliper C++ training program lives in `examples/mnist/train.cpp` and shares the CNN, dataset lookup, and training step through `examples/mnist/mnist_common.hpp` ([MNIST](../examples/mnist.md#caliper-c-training-program)).

## Model and Data

The model, optimizer, loss, and dataset pipeline live in `examples/mnist/mnist_common.hpp` and follow the published PyTorch MNIST reference in C++ (`pytorch/examples/cpp/mnist/mnist.cpp`). `NetImpl` defines two convolution layers (`conv1`, `conv2`), a 2-D dropout layer (`conv2_drop`), and two linear layers (`fc1`, `fc2`). The forward pass applies 2x2 max pooling and ReLU after each convolution, then flattens to 320 units. Next it applies `fc1`, ReLU, dropout (`p = 0.5`), and `fc2`, and returns `log_softmax` over 10 classes. Two helper methods (`conv1_activations` and `hidden`) expose intermediate feature maps and the 50-D `fc1` output for live inspection.

```cpp title="examples/mnist/mnist_common.hpp (model)"
--8<-- "examples/mnist/mnist_common.hpp:model"
```

Training uses `torch::optim::SGD` with `lr = 0.01` and `momentum = 0.5` against `torch::nn::functional::nll_loss`. The dataset pipeline applies `torch::data::transforms::Normalize<>(0.1307, 0.3081)` and `Stack<>()`, with batch size 64 for training, batch size 1000 for testing, and 10 epochs.

The instrument reads the four uncompressed IDX files (`train-images-idx3-ubyte`, `train-labels-idx1-ubyte`, `t10k-images-idx3-ubyte`, and `t10k-labels-idx1-ubyte`) through `torch::data::datasets::MNIST`. `find_mnist_dir()` checks `CALIPER_MNIST_DATA_DIR` first and then `~/.cache/caliper/mnist` (or `%USERPROFILE%\.cache\caliper\mnist` on Windows), under both `<root>/MNIST/raw` and `<root>`. Populate that shared cache once with `python -m caliper.examples.mnist`:

```bash
python -m caliper.examples.mnist --mode none --steps 1
```

If the cache is absent when the instrument opens, `on_init` still succeeds. The **MNIST: Training** window displays the expected folder path and a `Retry cache lookup` button. This example shares the Python cache to avoid duplicate downloads. For private downloads or checkpoints, write files under `host.data_dir()` ([Instrument Debugging](instrument-debugging.md#data-location)). Store content-addressed blobs through [`caliper.artifacts.v1`](services/caliper-artifacts-v1.md).

## Manifest and Build

**MNIST Example** requires a Caliper build with LibTorch enabled (`CALIPER_WITH_TORCH=ON`) and an installed `caliper-sdk` (`0.3`). A package installed from `release-notorch` (`CALIPER_WITH_TORCH=OFF`) names no LibTorch and fails configure when an instrument requests `TORCH`. Build Caliper App and install Caliper SDK first, as [Installation](../introduction/installation.md) shows.

The manifest declares four required services and two optional services:

```toml title="examples/mnist/mnist.caliper.toml"
--8<-- "examples/mnist/mnist.caliper.toml"
```

The `CMakeLists.txt` file finds `caliper-sdk` `0.3` and passes `TORCH` to `caliper_add_instrument()`:

```cmake title="examples/mnist/CMakeLists.txt (instrument)"
--8<-- "examples/mnist/CMakeLists.txt:instrument"
```

`caliper_add_instrument(mnist ... TORCH)` links the LibTorch recorded by the package and stamps `[compat].torch` beside `[build].sdk` and `[build].ui_stack` into the built manifest ([Caliper SDK Package](sdk-package.md#libtorch-linking)). Copy `examples/mnist` (or `$HOME/caliper-sdk/share/caliper-sdk/examples/mnist`) to a standalone folder and build against `$HOME/caliper-sdk`:

```bash
# 1. Once, in the Caliper checkout: build with CALIPER_WITH_TORCH=ON and install Caliper SDK
cmake --preset release -DCALIPER_WITH_TORCH=ON
cmake --build --preset release
cmake --install cmake-build-release --prefix "$HOME/caliper-sdk" --component sdk
CALIPER="$PWD/cmake-build-release/caliper"

# 2. Copy and build the MNIST instrument standalone
mkdir -p "$HOME/caliper-instruments"
cp -R "$HOME/caliper-sdk/share/caliper-sdk/examples/mnist" "$HOME/caliper-instruments/mnist"
cd "$HOME/caliper-instruments/mnist"
cmake -S . -B build -DCMAKE_PREFIX_PATH="$HOME/caliper-sdk" -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

Validate the built library and stamped manifest with Caliper CLI (`caliper check`), then launch it with `caliper dev`:

```bash
"$CALIPER" check build/instruments
"$CALIPER" dev build/instruments
```

`caliper check` prints `READY` when the manifest, Instrument ABI epoch, UI-stack hash, and LibTorch version match Caliper App:

```text
READY  ai.caliperapp.mnist  0.1.0  library  <instrument folder>/build/instruments
1 of 1 instruments pass the checks
```

Set `CALIPER_AUTOLAUNCH=ai.caliperapp.mnist` before `caliper dev` to open **MNIST Example** directly without the landing screen.

## Background Training

`MnistInstrument` separates compute from drawing, and `on_frame` stays responsive on every frame. In `on_init`, it resolves `caliper::Jobs`, `caliper::Device`, `caliper::Metrics`, and `caliper::Bridge`. When the cached IDX files are present, it submits `train_job` to [`caliper.jobs.v1`](services/caliper-jobs-v1.md) on a host worker thread.

### Device Selection

`select_torch_device()` queries [`caliper.device.v1`](services/caliper-device-v1.md) through `caliper::Device::query(*st.host)`. On Apple Silicon, it maps `CALIPER_DEV_METAL` to `torch::kMPS` when `torch::mps::is_available()` is true. On Windows and Linux, it maps `CALIPER_DEV_CUDA` to `torch::kCUDA` when `torch::cuda::is_available()` is true. Otherwise it selects `torch::kCPU`.

Before training starts, `select_torch_device()` executes a two-sample forward, `nll_loss`, `backward`, and `SGD` step on the candidate GPU and synchronizes it. If the installed LibTorch rejects any operation on that device, the function logs the error through [`caliper.log.v1`](services/caliper-log-v1.md) and falls back to CPU cleanly.

### Snapshot Updates

`train_job` keeps every LibTorch operation on the worker thread and honors cooperative cancellation within 100 ms. Before each training batch and each test batch, it polls `ctl->cancelled(ctl)` and returns at once when cancelled. While paused, the loop sleeps 20 ms per iteration and still polls `ctl->cancelled(ctl)`. Each step also updates the jobs tray of Caliper App through `ctl->progress(...)`.

When [`caliper.metrics.v1`](services/caliper-metrics-v1.md) is present, `train_job` records hyperparameters with `hparams_json`, logs `train/loss`, `train/accuracy`, `test/loss`, and `test/accuracy` scalars, and records `fc1/weight` histograms. A `RunGuard` calls `end_run` on every exit path, even after cancellation or an exception.

`publish_step()` and `publish_probe()` prepare snapshots outside the mutex to prevent frame contention. Each function detaches tensors, moves them to CPU float32, and builds the 2-D mosaics first. Then it locks `st->mtx` briefly, swaps the snapshots into `MnistState`, and increments a generation counter:

- **`filter_gen`:** Increments on every training step after `publish_step()` updates `loss_hist`, `acc_hist`, and `filter_mosaic`.
- **`probe_gen`:** Increments at step 0, step 1, every 10 steps (`kProbeEvery = 10`), and at the end of each epoch after `publish_probe()` updates `act_mosaic`, `fc1_weights`, and the 512-digit 3-D embedding.

### Bounded Teardown

In `on_cleanup()`, the instrument clears `paused`, cancels the active job, and waits up to 5 seconds for `is_running()` to turn false. Then it releases both GPU textures on the frame thread before destruction:

```cpp title="examples/mnist/mnist.cpp (cleanup)"
--8<-- "examples/mnist/mnist.cpp:cleanup"
```

## Live Views

`on_frame` takes one mutex snapshot per frame, uploads updated textures on the frame thread, and docks three windows through `caliper::ui::dock_hint` ([`caliper.ui.v1_1`](services/caliper-ui-v1-1.md)). These windows render the same live views as `python/caliper/examples/mnist.py`:

| Window | Dock Role | Views | Update Source |
|---|---|---|---|
| **MNIST: Training** | `CALIPER_DOCK_SIDE_TOP` | Device label, `Play`/`Pause`, `Restart`, progress bar, `loss` and `accuracy` curves (ImPlot) | Every step (`loss`, `batch` accuracy) and each epoch (`test` accuracy) |
| **MNIST: Weights** | `CALIPER_DOCK_SIDE_BOTTOM` | 40-bin `fc1.weight.hist` histogram (ImPlot) | Every probe (`16,000` weights of `fc1.weight`) |
| **MNIST: Features** | `CALIPER_DOCK_CENTRAL` | 3-D `fc1` embedding cloud (`ImPlot3D`), `conv1` filter mosaic (`RdBu`), `conv1` ReLU activation mosaic (`Viridis`) | Every step (`conv1` filters) and every probe (`conv1` activations and 3-D embeddings) |

In **MNIST: Features**, the left column plots 512 fixed test digits in `ImPlot3D::PlotScatter`. The worker multiplies the 50-D post-ReLU `fc1` outputs by a fixed orthonormal `(50, 3)` projection matrix. Modified Gram-Schmidt builds this matrix on CPU from seed 0, thus it does not depend on LAPACK or MPS QR kernels. When `probe_gen` advances, `on_frame` partitions the 512 points into 10 digit-class series with the Tab10 palette. It updates axis bounds when `auto-fit` is active or when you click `Refit`.

The right column displays two tiled 2x5 mosaics through [`caliper.tensor_bridge.v1`](services/caliper-tensor-bridge-v1.md). `filter_mosaic` scales the 10 `5x5` `conv1` kernels by 8x with 4 px padding into an `(84, 216)` float32 tensor. It normalizes values to `[-1, 1]` and applies `CALIPER_CMAP_RDBU`. `act_mosaic` scales the 10 `24x24` `conv1` ReLU maps of test digit 0 by 2x with 4 px padding into a `(100, 256)` float32 tensor. It normalizes values to `[0, 1]` and applies `CALIPER_CMAP_VIRIDIS`.

When `filter_gen` or `probe_gen` advances, `update_mapped_texture()` wraps the CPU float32 tensor with `caliper::adapters::to_tensor(cpu_f32)`. It creates each GPU texture once with `bridge.texture_from_tensor_mapped(&*ct, cmap, vmin, vmax)` and reuses it on later updates with `bridge.update_texture(tex, &*ct)`. Then `on_frame` draws each texture with `ImGui::Image(caliper::Bridge::imtex(tex), ...)`. If `caliper.tensor_bridge.v1` is absent, `draw_heatmap_fallback()` renders an ImPlot heatmap with a visible fallback notice instead. For zero-copy GPU-resident uploads directly from MPS or CUDA tensors, see [Adapters](adapters.md) and [Torch per Platform](torch-per-platform.md).

## Instrument Source

The code block below embeds `examples/mnist/mnist.cpp` verbatim:

```cpp title="examples/mnist/mnist.cpp"
--8<-- "examples/mnist/mnist.cpp"
```
