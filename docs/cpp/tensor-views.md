---
kind: procedure
---

# Tensor Views

A C++17 program publishes live heatmaps, scalar curves, 3-D point clouds, and histograms from CPU or Metal tensors. Configure your target first through [CMake Setup](cmake-setup.md). For full option fields, see [View and Data Calls](view-calls.md).

## Heatmaps and Named Dimensions

Include `<caliper/caliper.hpp>`, open a transport, and pass a `caliper::TensorView` to `caliper::show()`. Set `ShowOptions::dims` and `data_view_json` to lay out a 3-D filter bank as one tiled mosaic:

```cpp
#include <caliper/caliper.hpp>
#include <vector>

caliper::serve();

std::vector<float> filters(32 * 3 * 3, 0.25f);
auto tv = caliper::TensorView::from_vector(filters, {32, 3, 3});

caliper::ShowOptions opts;
opts.cmap = "rdbu";
opts.dims = {"filter", "height", "width"};
opts.data_view_json = R"({"tile":"filter"})";

caliper::show(tv, "conv1.filters", opts);
```

A 3-D `(H, W, 3)` or `(H, W, 4)` `U8` tensor displays automatically as an RGBA image. Set `ShowOptions::raw = true` to pass `CALIPER_NET_SNAP_RAW` and `CALIPER_LIVE_SNAP_RAW`. Viewers then draw the heatmap or image 1:1 at canvas origin `(0, 0)` with no window chrome for byte-exact tests.

## Scalar Series

Call `caliper::series()` to append scalar metrics such as loss or throughput. Pass a single `double`, a contiguous `const float*` batch, or a `TensorView`:

```cpp
double loss = 0.42;
caliper::series(loss, "loss");

std::vector<float> batch_metrics = {0.81f, 0.84f, 0.86f};
caliper::series(batch_metrics.data(), batch_metrics.size(), "accuracy");
```

Each series retains up to `kSeriesNetworkRetain` (`1,048,576`) recent floats in memory. A viewer that attaches late receives that retained history before live deltas arrive.

## Point Clouds

Call `caliper::points()` with an `(N, 2)` or `(N, 3)` coordinate tensor. Pass an optional second `TensorView` for scalar colormap values or integer class labels:

```cpp
std::vector<float> xyz(1000 * 3, 0.0f);
std::vector<int32_t> labels(1000, 0);

auto coords = caliper::TensorView::from_vector(xyz, {1000, 3});
auto cls = caliper::TensorView::from_vector(labels, {1000});

caliper::PointsOptions popts;
popts.classes = 10;
caliper::points(coords, cls, "embedding", popts);
```

When you omit `PointsOptions::classes`, the second tensor maps through `popts.cmap` as a continuous scalar attribute.

## Histograms

Call `caliper::histogram()` to bin values into equal-width buckets. Customize bucket count and explicit bounds through `HistogramOptions`:

```cpp
std::vector<float> weights(4096, 0.1f);
auto wtv = caliper::TensorView::from_vector(weights, {64, 64});

caliper::HistogramOptions hopts;
hopts.bins = 64;
hopts.min = -1.0;
hopts.max = 1.0;

caliper::histogram(wtv, "fc1.weight.hist", hopts);
```

When `min` or `max` stays unset, Caliper computes finite bounds from the tensor values automatically.

## Metal Buffers and Grouped Offers

Wrap a Metal buffer without a host copy through `TensorView::from_metal()`. Attach a lazy `to_cpu` callback. Network viewers then receive bytes only when subscribed:

```cpp
auto mtl_view = caliper::TensorView::from_metal(
    mtl_buf_ptr,
    byte_offset,
    caliper::DType::F32,
    {128, 128},
    {},
    owner_ptr,
    [&]() { return stage_buffer_to_cpu(); }
);
caliper::publish("layer1.act", mtl_view);
```

When a program holds many layers, register one grouped view with `caliper::offer()` and refresh individual sources with `Session::update_source()`. Unselected sources perform zero copy work.

## Rate Limits and Shutdown

Every view defaults to `kDefaultRateHz` (`60.0` Hz). Set `rate_hz = 0.0` to snapshot on every call when a slot is free. Set a lower frequency to reduce CPU and socket work. Call `caliper::close()` before program exit to stop background threads and remove local session files cleanly.
