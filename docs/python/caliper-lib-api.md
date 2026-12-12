# Caliper Py Reference

Caliper Py gives a PyTorch script live views of its tensors, run control, and model interpretability. The package version is `0.1.0`, and `caliper.__version__` is `"0.1.0"`. The Apple Silicon wheel uses the `macosx_14_0_arm64` tag. The Linux aarch64 source build supplies a wheel for headless CUDA training and network streaming. Both wheels require Python 3.12 or later. See [Installation](../introduction/installation.md) and [Linux aarch64 Training Build](../development/setup-and-build.md#linux-aarch64-training-build).

The calls of Caliper Py and `caliper.live` live on these pages:

- [View Calls](view-calls.md): `show`, `points`, `series`, `histogram`, and `watch`, with the rate limit.
- [Routes and Inspection](routes-and-inspection.md): routing, `session`, `window`, `offscreen`, `run`, `spin`, `flush`, `close`, `remove`, the inspection helpers, and `caliper.live`.
- [Network Streaming Calls](network-streaming-calls.md): `serve`, `connect`, and `widget`.
- [Scene Calls](scene-calls.md): `scene` and its calls for points, lines, arrows, boxes, meshes, images, depth, segmentation, cameras, entity transforms, the class table, and clears.
- [Data View Calls](data-view-calls.md): `dims`, `data_view`, `set_data_view`, `offer`, and `update`.
- [Run Control Calls](run-control-calls.md): `step`, `pause`, `param`, `action`, `items`, and `controls`.
- [Interpretability Calls](interpretability-calls.md): `publish`, `load_backend`, `Tracer`, `Graph`, `FeatureIndex`, `LiveFeatureIndex`, `patch_sweep`, and test backend builders in `caliper.interp`.

[Live Sessions](live-streaming.md) explains the design, and [MNIST](../examples/mnist.md) walks through a complete training script.

Importing the package does not touch GLFW, AppKit, Metal or torch. The native extension loads on first use. Tensor arguments are torch tensors, and anything else goes through `torch.as_tensor`. The calls detach tensors before use.

## Constants and Types

::: caliper.CMAPS

::: caliper.SERIES_CAPACITY

::: caliper.DEFAULT_RATE_HZ

::: caliper.ShowStats
    options:
      members: false

The native module attributes `HAVE_VIEWS`, `HAVE_LIVE_VIEWS`, `VIEW_FLAG_RAW`, `VIEW_FLAG_WAIT_GPU`, `EMBED_API_VERSION` and `HEATMAP_IMAGE_VIA_LIVE_APPLY` have no Python source. Reading one loads the extension.

View names in a session are 1 to 63 bytes, and a session holds at most 64 views. Reusing a name with another kind rebuilds the view. A change of shape, dtype or device reallocates its slots.

## Environment Variables

| Variable | Effect |
|---|---|
| `CALIPER_SESSION` | `0` stops the first view call from opening a session (default `1`) |
| `CALIPER_DATA_DIR` | Root of the session files (`<root>/live`) for the script, Caliper App, and Caliper Viewer (`caliper-viewer`). Also the data folder of the Caliper C++ view part when no `data_dir` is set. For the app, it moves the app-data folder ([Folders and Environment](../reference/folders-and-environment.md#app-data-folder)) |
| `CALIPER_VIEWER` | Path of `caliper-viewer` for `auto_launch` and `viewer_executable()` |
| `CALIPER_PY_LOG` | Non-empty and not `0`: echo the log lines of the in-process core to stderr |
| `CALIPER_PY_LIVE_APPLY` | `0`: in-process heatmaps and images use the Caliper C++ view part v1.2 view path (`view_tensor` with `WAIT_GPU` on the frame thread) instead of typed live views |

## Threading

Any thread may call the view calls (`show`, `points`, `series`, `histogram` and the hooks of `watch`), `flush`, `remove` and `stats`. A module lock serializes them. `window()` and `offscreen()` must be called from the main thread. `run()`, `frame()` and `spin()` must also be called from the main thread while a real window is open. They raise `RuntimeError` otherwise.
