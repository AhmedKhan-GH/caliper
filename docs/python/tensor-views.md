---
kind: procedure
---

# Tensor Views

A training script publishes live heatmaps, scalar curves, 3-D point clouds, and histograms directly from PyTorch tensors. Install the `caliper` Python package as [Installation](../introduction/installation.md) describes, and see [MNIST](../examples/mnist.md) for a complete runnable script using the canonical MNIST `Net` (`conv1`, `conv2`, `fc1`, `fc2`).

## Filter Mosaics and Activations

Call `caliper.show()` to publish 2-D matrices, RGBA images, or multi-channel mosaics. Naming dimensions with `dims=` and passing `data_view={"tile": "filter"}` lays out all 32 `conv1` filters of `Net` in one grid while letting viewers switch to individual filters:

```python
caliper.show(
    model.conv1.weight.squeeze(1),
    "conv1.filters",
    cmap="rdbu",
    dims=("filter", "height", "width"),
    data_view={"tile": "filter"},
)
caliper.show(conv1_act, "conv1.act")
```

In this snippet, `model.conv1.weight.squeeze(1)` has shape `(32, 3, 3)`, and `conv1_act` holds the `(32, 26, 26)` feature maps for one test digit. Both calls return immediately without waiting for the GPU or the viewer.

## Scalar Series Without GPU Sync

Call `caliper.series()` to append scalar metrics such as training loss or batch accuracy. Pass device tensors directly instead of calling `.item()`, because `.item()` forces PyTorch to drain the GPU queue on every batch:

```python
loss = F.nll_loss(output, target)
accuracy = (output.argmax(dim=1) == target).float().mean()

caliper.series(loss, "loss")
caliper.series(accuracy, "accuracy")
```

Caliper detaches each 0-D tensor on its compute device and records every value in order. Each series retains up to `1,048,576` recent points so a viewer that attaches late draws the full curve.

## Embedding Point Clouds

Call `caliper.points()` to display 2-D or 3-D coordinates colored by class label or scalar value. Projecting the 128-unit `fc1` hidden activations of `Net` through a fixed orthonormal `(128, 3)` matrix `proj` updates a live 3-D digit cloud:

```python
with torch.no_grad():
    coords = hidden @ proj
caliper.points(coords, probe_y, "embedding", classes=10)
```

`coords` has shape `(N, 3)` and `probe_y` holds integer digit labels from `0` to `9`. Computing the projection inside `torch.no_grad()` keeps autograd memory clean and keeps tensors on the device.

## Weight Histograms

Call `caliper.histogram()` to bin weights, activations, or gradients directly on the tensor's compute device:

```python
caliper.histogram(model.fc1.weight, "fc1.weight.hist", bins=64)
```

Caliper computes bin counts on the GPU without triggering a synchronous host readback. Viewers display the distribution bars with min-max bounds and sample counts.

## Rate Control and Cleanup

Every view call obeys a 60 Hz rate limit by default and performs no GPU work while no viewer attaches. Pass `rate=` (snapshots per second, or `0` for every call) to change the cadence of one view. Call `caliper.close()` at program exit to flush pending snapshots cleanly. Full signatures and layout rules are in [View Calls](view-calls.md).
