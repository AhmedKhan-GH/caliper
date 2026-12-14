---
kind: procedure
---

# Model Watching

`caliper::watch()` instruments a LibTorch `torch::nn::Module` in one call. It publishes activation views, optional gradient views, grouped layer pickers, a 3-D module graph, and live learning rate control. Configure LibTorch and `Caliper::Caliper` first through [CMake Setup](cmake-setup.md).

## Model and Optimizer Watch

Include `<caliper/torch.hpp>` and pass both your model and optimizer to `caliper::watch()` before the loop starts. Keep the returned `caliper::WatchHandle` alive until the run ends:

```cpp
#include <caliper/torch.hpp>
#include <torch/torch.h>

auto model = std::make_shared<Net>();
model->to(device);
torch::optim::Adam optimizer(model->parameters(), torch::optim::AdamOptions(1e-3));

auto watch = caliper::watch(model, optimizer);

for (int step = 0; step < 500; ++step) {
    optimizer.zero_grad();
    auto out = model->forward(batch_x);
    auto loss = torch::nll_loss(out, batch_y);
    loss.backward();
    optimizer.step();
}

watch.remove();
```

An optimizer argument activates five behaviors automatically:

- **Automatic server:** Calls `serve()` on the session when no server or hub link is active.
- **Post-backward checkpoint:** Queues a callback at the end of `loss.backward()` that calls `Session::step()` before `optimizer.step()` updates weights. Do not call `caliper::step()` manually when you pass an optimizer.
- **Loss and `lr` curves:** Publishes the `loss` series from the last 0-D loss tensor and `lr` from group 0.
- **Live `lr` slider:** Registers a log-scale `lr` parameter from `start_lr / 1000` to `max(start_lr * 10, 2.0)`. A viewer edit scales every parameter group by the same factor.
- **3-D module graph:** Publishes the `model` 3-D scene with one box per module. On macOS, it also enables GPU programs and installs `torch::mps::commit()` for Apple Silicon MPS.

## Model-Only Watch

When you run inference or manage checkpoints without an optimizer, omit the optimizer argument. Call `caliper::step()` once per batch:

```cpp
caliper::serve();

caliper::WatchOptions wopts;
wopts.activations = true;
wopts.gradients = false;
wopts.every = 10;

auto watch = caliper::watch(model, wopts);

for (int step = 0; step < 200; ++step) {
    auto out = model->forward(batch_x);
    caliper::step(step);
}
```

`WatchHandle` is move-only RAII. Its destructor calls `remove()` to unregister ATen callbacks, remove gradient hooks, delete watch views, and unpublish `live:<name>` tensors.

## Activations, Gradients, and Groups

By default, `WatchOptions` sets `activations = true`, `gradients = false`, `groups = true`, `every = 1`, and `scene = true`.

- **Individual views:** Publishes `<module>.act` heatmaps on forward calls. When `gradients = true`, it adds `<module>.<param>.grad` (`rdbu`) for 2-D+ parameters.
- **Grouped views:** Offers `weights`, `activations`, and `gradients` data views (up to 64 sources each). Viewers then switch layers on demand. Set `group_prefix` to namespace those views when you watch multiple models in one session.
- **Module filters and cadence:** Set `include` to glob patterns such as `{"conv*", "fc1"}` to restrict watched modules. Set `every` to sample one of every `N` forward calls, or set `rate_hz` to bound snapshot frequency.

## Direct LibTorch View Calls

`<caliper/torch.hpp>` also provides `torch::Tensor` overloads for `show()`, `points()`, `series()`, `histogram()`, and `publish()`. Each overload converts CPU, MPS, and CUDA tensors through `caliper::from_torch()` with no host copy on conversion:

```cpp
caliper::show(conv1_act, "conv1.act");
caliper::series(loss, "loss");
caliper::publish("fc1.weight", model->fc1->weight);
```

On Linux, CMake builds `libcaliper_cpp.so` for headless network sessions and CUDA tensor sends ([Linux Training Build](../development/setup-and-build.md#linux-training-build)). CUDA tensors synchronize when `libcaliper_cpp.so` copies them into host wire buffers for subscribed viewers. `torch::mps::commit()` applies only to Apple Silicon MPS. Bridge a remote session on Linux CUDA to Caliper App on macOS (`caliper --url`) or Caliper Web with `ssh -L`. `Caliper::Embed` targets macOS and Windows, and `libcaliper_producer.dylib` loads on macOS only. Linux training binaries run headless without embedded windows or GPU derive programs.

See [LibTorch Adapter Calls](torch-calls.md) for every overload and option field. For a complete training program that pairs `caliper::watch()` with live views, GPU probe tensors, and `Caliper::Embed`, see `examples/mnist/train.cpp` in [MNIST](../examples/mnist.md#caliper-c-training-program).
