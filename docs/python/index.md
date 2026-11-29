# Caliper Python

Caliper Python adds live tensor views, run control, and model interpretability to PyTorch scripts and notebooks. A script calls `caliper` functions inside a normal training loop and keeps full speed while viewers attach and detach. Package setup is in [Installation](../introduction/installation.md), and a complete end-to-end training script is in [MNIST](../examples/mnist.md).

## Package Architecture

Every view call in the package snapshots a tensor on its compute device and offers that snapshot to each open route. A local live session writes into POSIX shared memory on macOS Metal, while an in-process window renders on a background thread. A network stream sends snapshots over a loopback WebSocket to Caliper Web, a notebook widget, Caliper App, or a `caliper serve` hub.

```mermaid
flowchart LR
    script["Training Script"] -->|shared memory| viewer["Caliper App or Caliper Viewer"]
    script -->|WebSocket| browser["Caliper Web or Widget"]
    script -->|WebSocket| hub["Hub"]
    hub -->|WebSocket| browser
    browser -->|controls| script
```

With no viewer attached, a view call performs one atomic check and returns without GPU work. A training loop never waits for the display, the socket, or the viewer. Four optional C++ and nanobind extensions accelerate in-process rendering, shared-memory transport, GIL-free network I/O, and GPU derive programs.

## Concepts

The concept pages explain how Caliper Python moves tensors, avoids waits, and hosts controls and interpretability:

- [Live Sessions](live-streaming.md): Session lifecycle, viewer attachment, display modes, slot rings, and rate limits.
- [Data Views](data-views.md): View kinds and device-side slicing, reduction, tiling, and budgets.
- [Zero-Copy Tensors](zero-copy-tensors.md): Metal and Vulkan tensor handoff, sync rungs, and imported allocations.
- [Native Modules](native-modules.md): The four C++ extensions (`_native`, `_live`, `_netio`, and `_producer`).
- [Network Streaming](network-streaming.md): Loopback WebSocket transport, latest-wins delivery, and hub routing.
- [Run Control](run-control.md): Checkpoints, live parameters, actions, interventions, and control permissions.
- [Interpretability Layer](interpretability-layer.md): Backends, sparse dictionaries, feature indexes, attribution graphs, steering, and hosted inference.

## Guides

Each guide shows one focused task with short code snippets:

- [Tensor Views](tensor-views.md): Publish heatmaps, series, 3-D point clouds, and histograms from a training step.
- [Model Watching](model-watching.md): Attach `caliper.watch()` to a PyTorch model and optimizer.
- [Caliper Viewer Attachment](script-attachment.md): Connect Caliper App, Caliper Viewer (`caliper-viewer`), an in-process window, or notebook widgets.
- [Network Streams](stream-links.md): Stream from one script with `caliper.serve()` or route multiple runs through `caliper serve`.
- [Script Control](script-control.md): Add checkpoints, live parameters, actions, pauses, and linked selections.
- [Model Interpretability](interpretability.md): Load a transformer backend, inspect features, trace circuits, steer logits, and run patch sweeps.

## Reference

The reference pages list every public symbol, option, and environment variable in Caliper Python:

- [Caliper Python Reference](caliper-lib-api.md): Package constants, types, environment variables, and threading rules.
- [View Calls](view-calls.md): `show`, `points`, `series`, `histogram`, `watch`, and rate limits.
- [Routes and Inspection](routes-and-inspection.md): Route lifecycle, inspection helpers, and `caliper.live`.
- [Network Streaming Calls](network-streaming-calls.md): `serve`, `connect`, and `widget`.
- [Data View Calls](data-view-calls.md): `dims`, `data_view`, `set_data_view`, `offer`, and `update`.
- [Run Control Calls](run-control-calls.md): `step`, `pause`, `param`, `action`, `items`, `controls`, and managed runs.
- [Scene Calls](scene-calls.md): 3-D and 2-D geometry batches, cameras, transforms, and clears.
- [Caliper Viewer](viewer.md): Command-line options, display layouts, pickers, and run bar behavior.
