---
kind: procedure
---

# Model Watching

`caliper.watch()` instruments a PyTorch model with one call to publish training curves, a 3-D module graph, optional activation and gradient views, and live intervention points. Setup steps live in [Installation](../introduction/installation.md), and the full MNIST training script is in [MNIST](../examples/mnist.md).

## Model and Optimizer Watch

Pass both the MNIST `Net` (`conv1`, `conv2`, `fc1`, `fc2`) and its optimizer to `caliper.watch()` before training starts:

```python
model = Net().to(device)
optimizer = torch.optim.Adadelta(model.parameters(), lr=1.0)
watch = caliper.watch(model, optimizer, activations=False, groups=False)
```

Passing an optimizer activates four behaviors automatically:

- **Stream server:** Starts `caliper.serve()` if no server runs and keeps the shared-memory session closed so views never duplicate in the Caliper app.
- **Automatic checkpoint:** Attaches a step pre-hook to `optimizer.step()` that calls `caliper.step()` once per batch before weights update. Do not call `caliper.step()` manually when you pass an optimizer.
- **Automatic views:** Publishes the `loss` series from the last 0-D `backward()` tensor and the `lr` series from parameter group 0. It also publishes the `model` scene with one box per watched module.
- **Live learning rate:** Registers a log-scale `lr` parameter slider that scales every optimizer group cleanly, even under a PyTorch learning rate scheduler.

Remove all hooks and restore scheduled learning rates when training ends, or wrap the training call in a `with caliper.watch(...)` block:

```python
watch.remove()
```

## Model-Only Watch

When a script runs inference or manages its own checkpoint loop without an optimizer, call `caliper.watch(model)` and call `caliper.step()` once per batch:

```python
watch = caliper.watch(model, activations=True, gradients=False, every=10)
# Inside each batch step:
output = model(data)
caliper.step()
```

In a managed run launched by the Caliper app (`CALIPER_RUN_DIR` set), `caliper.watch(model)` hooks each forward pass as the checkpoint automatically. Omit manual `caliper.step()` calls in managed runs as well.

## Activations, Gradients, and Groups

By default, `caliper.watch()` sets `activations=True`, `gradients=False`, and `groups=True`. Forward hooks publish `<module>.act` heatmaps for each leaf module, and setting `gradients=True` adds backward hooks for `<module>.<param>.grad`.

With `groups=True`, Caliper also registers grouped `weights`, `activations`, and `gradients` data views whose picker switches between layers on demand. Pass `include=["conv*", "fc1"]` to limit hooked modules by glob pattern or callable, and pass `every=N` to sample every `N`th hook invocation. Set `scene=False` to skip the `model` module-graph scene.

## Built-In Intervention Points

A watched script announces the `interventions` and `programs` capabilities over the stream without extra user code. Caliper automatically discovers intervention points on `Net`:

| Point Pattern | Scope on `Net` | Example Point |
|---|---|---|
| `<module>` | Any named module output | `conv1`, `conv2`, `fc1`, `fc2` |
| `<module>#<channel>` | Single output channel of a `ConvNd` layer (up to 256 channels) | `conv1#3`, `conv2#12` |
| `<module>#<head>` | Single attention head of a multi-head attention layer | `blocks.0.attn#2` |

Viewers and agents can ablate, scale, clamp, add to, or patch any listed point such as `conv1#3` or `fc1` at step boundaries while training runs. See [Run Control](run-control.md) for checkpoint rules and [Run Control Calls](run-control-calls.md#watch-with-an-optimizer) for full argument details.
