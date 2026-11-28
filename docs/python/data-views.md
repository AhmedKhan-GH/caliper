---
kind: concept
---

# Data Views

A data view lets each viewer select which slice, projection, or reduction of a tensor leaves the compute device. The `caliper` Python package pairs seven live view kinds with this device-side data-view engine so large tensors stay small on the wire and clear on screen.

```mermaid
flowchart TB
    viewer["Viewer"] -->|request| index["Index"]
    subgraph producer["Producer Device"]
        index -->|selected data| reduce["Reduction"]
        reduce -->|reduced data| tile["Mosaic"]
        tile -->|laid out data| budget["Budget"]
    end
    budget -->|snapshot with resolved data view| viewer
```

A viewer request moves through indexing, reduction, mosaic layout, and budget enforcement on the producer device before a snapshot leaves GPU memory.

## View Kinds

The `caliper` Python package provides seven live view kinds. Each call matches a distinct data shape and visual representation.

| Call | View Kind | Visual Representation | Typical Data |
|---|---|---|---|
| `caliper.show()` | Heatmap | 2-D pseudocolor grid or tiled mosaic with colorbar | Weight matrices, filter grids, attention maps, feature maps |
| `caliper.show()` | Image | Equal-aspect RGBA frame (`(H, W, 3/4)` or `(3/4, H, W)`) | Input images, rendered frames, visual reconstructions |
| `caliper.points()` | Points | Interactive 2-D plane or 3-D point cloud colored by class or scalar | Hidden-layer embeddings, latent projections |
| `caliper.series()` | Series | Append-only curve over step index with retained history | Loss, accuracy, learning rate, scalar metrics |
| `caliper.histogram()` | Histogram | Device-binned distribution bars over value ranges | Weight, activation, and gradient distributions |
| `caliper.scene()` | Scene | 2-D or 3-D entity tree of points, lines, meshes, boxes, cameras, and images | Model graphs, spatial geometry, camera rigs |
| `caliper.watch()` | Model Watch | Automatic `loss` and `lr` series, `model` scene, and grouped tensor views | Whole-model training and inference monitoring |

Heatmaps and images share the `caliper.show()` entry point. The package picks an image when the tensor holds 3 or 4 color channels, and it picks a heatmap otherwise. A 3-D tensor with arbitrary channel count renders as a tiled channel mosaic unless a data view selects another layout.

A `caliper.watch(model, optimizer)` call builds composite views automatically. It publishes the `loss` and `lr` series and draws each watched module as a box inside the `model` scene. It also creates optional grouped `weights`, `activations`, and `gradients` views that switch layers through source pickers.

## Data View Components

A data view decides which tensor elements travel, while the live view kind decides how the viewer draws them. The idea matches a tensor view in PyTorch or a logical view in a database.

| Component | Role |
|---|---|
| Source | One named tensor offered by a view, with named dimensions and sizes. |
| Index | Selection of one integer position (which drops the dimension) or a `[start, stop, step]` range (which keeps it). |
| Reduction | Device-side `mean`, `sum`, `max`, `min`, or `norm` over one dimension. |
| Mosaic | Layout of one kept heatmap dimension into a 2-D grid of tiles (`tile`). |
| Budget | Cap that pools a heatmap (`max_extent`) or stride-samples points (`max_points`) to fit display and wire limits. |
| Resolved Data View | Full data-view dictionary with every default filled in by the producer. |

## Interactive Slicing and Reduction

A producer exposes interactive controls when it names tensor dimensions with `dims=`, such as `("layer", "sequence", "head", "query", "key")`, or offers multiple named sources through `caliper.offer()` and `caliper.watch()`. The stream advertises every source, dimension name, and dimension size in `VIEWS`. Each viewer builds interactive source and dimension pickers from that metadata.

A viewer request can select one source, slice or stride any dimension, reduce dimensions away, tile one extra dimension as a mosaic, and adjust the extent or point budget. The producer always applies operations in a fixed order on the tensor's compute device:

1. Select the source tensor.
2. Apply integer and range indexing in source dimension order.
3. Apply reductions (`mean`, `sum`, `max`, `min`, or `norm`) in dimension order.
4. Apply mosaic tiling for 3-D heatmaps.
5. Apply budget pooling or deterministic strided point sampling.

The producer keeps deterministic source order across all operations so hovered coordinates, pan ranges, and linked item indices match the original tensor rows and columns. If a request does not fit the live view kind, the producer refuses it with `bad_data_view`. For example, three untiled dimensions do not fit a heatmap, so the prior data view stays active. Every accepted reply and every snapshot carries the resolved data view so the viewer always knows what it displays.

## Subscriptions and Defaults

Each network subscription owns an independent data view. Two viewers or two notebook widgets can inspect different layers, heads, or reductions of the same view at the same time. The producer deduplicates identical resolved data views and computes each distinct view once per snapshot. A source that no active route selects performs no tensor work.

A script defines the default data view with the `data_view=` argument or with `caliper.set_data_view()`. Local shared-memory sessions and in-process windows draw that default, and every new network subscription starts from it. Even a plain view without explicit `dims=` exposes one default source named `data` over the network, which lets viewers zoom into a sub-range or request a smaller pooling budget.

## Rate and Budget

Sampling in time and data views divide transmission cost along two axes. The per-view rate limit controls how often snapshots run. Data views and budgets control how many bytes travel in each snapshot. Full call signatures and rules are in [Data View Calls](data-view-calls.md).
