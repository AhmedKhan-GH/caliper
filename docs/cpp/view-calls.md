---
kind: reference
figure: none
---

# View and Data Calls

View calls on `caliper::Session` publish heatmaps, images, point clouds, scalar series, histograms, audio clips, multi-source offers, and named GPU tensors. Free functions in `namespace caliper` forward to `default_session()` unless noted as `Session`-only below.

## `show`

```cpp
bool show(const TensorView& tensor, const std::string& name, const ShowOptions& opts = {});
```

Publishes a 2-D or higher tensor as a heatmap or RGBA image. A 0-D tensor expands to `{1, 1}`, and a 1-D tensor expands to `{1, N}`. A 3-D `U8` tensor with 3 or 4 color channels renders as an image automatically. Returns `false` if the rate limit skips the call.

| Field in `ShowOptions` | Type | Default | Purpose |
|---|---|---|---|
| `cmap` | `std::string` | `"viridis"` | Palette name passed to `colormap_index()` |
| `vmin`, `vmax` | `std::optional<double>` | unset | Fixed colormap bounds (auto-range when unset) |
| `raw` | `bool` | `false` | Set `CALIPER_NET_SNAP_RAW` / `CALIPER_LIVE_SNAP_RAW` to draw the heatmap or image 1:1 at canvas origin `(0, 0)` with no window chrome (for byte-exact tests) |
| `rate_hz` | `std::optional<double>` | unset | Per-view rate limit in Hz (`0.0` snapshots every call, default `60.0`) |
| `dims` | `std::vector<std::string>` | empty | Dimension names that match tensor rank (or rank minus 1 for images) |
| `data_view_json` | `std::string` | empty | JSON default data view (`index`, `reduce`, `tile`, `budget`) |
| `items` | `std::string` | empty | Item space name linked to axis 0 |
| `dim_items` | `std::map<std::string, std::string>` | empty | Map from dimension name to item space name |

## `points`

```cpp
bool points(const TensorView& xyz, const std::string& name, const PointsOptions& opts = {});
bool points(const TensorView& xyz, const TensorView& aux_or_labels, const std::string& name,
            const PointsOptions& opts = {});
```

Publishes an `(N, 2)` or `(N, 3)` point cloud. Local shared-memory sessions pad `(N, 2)` points with `z = 0`. Throws `std::invalid_argument` if `xyz` does not have shape `(N, 2)` or `(N, 3)`.

| Field in `PointsOptions` | Type | Default | Purpose |
|---|---|---|---|
| `classes` | `std::optional<int>` | unset | Integer class count when `aux_or_labels` holds class IDs |
| `cmap` | `std::string` | `"viridis"` | Palette name for scalar auxiliary values |
| `vmin`, `vmax` | `std::optional<double>` | unset | Fixed colormap bounds for scalar auxiliary values |
| `rate_hz` | `std::optional<double>` | unset | Per-view snapshot rate limit in Hz |
| `items` | `std::string` | empty | Item space name linked to point indices |

## `series`

```cpp
bool series(double value, const std::string& name, const SeriesOptions& opts = {});
bool series(const float* values, size_t count, const std::string& name, const SeriesOptions& opts = {});
bool series(const TensorView& values, const std::string& name, const SeriesOptions& opts = {});
```

Appends one scalar or a batch of float values to a named curve. Every call records all values in the network retain buffer (`kSeriesNetworkRetain` floats by default). `SeriesOptions` accepts `rate_hz` (paces local shared-memory publication) and `items` (item space name for series steps).

## `histogram`

```cpp
bool histogram(const TensorView& values, const std::string& name, const HistogramOptions& opts = {});
```

Bins all finite values of `values` into equal-width buckets. `HistogramOptions` holds `bins` (default `kDefaultHistogramBins`, `64`), `min` (`std::optional<double>`), `max` (`std::optional<double>`), and `rate_hz` (`std::optional<double>`).

## `audio`

```cpp
bool audio(const std::string& name, const float* samples, size_t frames, int channels,
           int sample_rate, const AudioOptions& opts = {});
bool audio(const std::string& name, const TensorView& samples, int sample_rate,
           const AudioOptions& opts = {});
void Session::enable_audio(bool enabled);
bool Session::audio_enabled() const;
```

Publishes frames-first float32 PCM audio with 1 or 2 channels and a sample rate from 8000 to 192000 Hz. Audio stays off by default. Enable audio with `CALIPER_AUDIO=1`, `ServeOptions::audio = true`, `ConnectOptions::audio = true`, or `Session::enable_audio(true)`. When audio is off, `audio()` checks argument metadata and returns `false` with no device copy or network send. `AudioOptions` holds `rate_hz` (`std::optional<double>`).

## Offers and Data Views

```cpp
void offer(const std::string& view_name, const std::vector<OfferSource>& sources,
           const OfferOptions& opts = {});
void Session::update_source(const std::string& view_name, const std::string& source_name,
                            const TensorView& tensor);
void Session::trigger_source(const std::string& view_name, const std::string& source_name);
void set_data_view(const std::string& view_name, const std::string& data_view_json);
std::string data_view(const std::string& view_name);
std::string Session::data_view(const std::string& view_name) const;
void remove(const std::string& name);
```

`offer()` registers a multi-source view. Viewers then switch sources on demand. `update_source()` and `trigger_source()` exist on `Session` and skip all copy work when no local or network viewer selects `source_name`. `set_data_view()` updates the default JSON data view and validates it before broadcast. `data_view()` returns the active default JSON string or an empty string when absent. `remove()` deletes any view, series, offer, or scene from local and network transports.

| Struct | Fields |
|---|---|
| `OfferSource` | `name` (`std::string`), `dims` (`std::vector<std::string>`), `sizes` (`std::vector<int64_t>`), `dtype` (`std::optional<DType>`), `getter` (`std::function<TensorView()>`) |
| `OfferOptions` | `kind` (`ViewKind`, default `Heatmap`), `cmap` (`"viridis"`), `vmin`, `vmax`, `rate_hz`, `default_data_view_json`, `dim_items` |

## Tensor Publication and GPU Programs

```cpp
void publish(const std::string& name, const TensorView& tensor);
void unpublish(const std::string& name);
void Session::enable_programs(bool enabled);
void Session::enable_interventions(bool enabled);
void Session::set_pre_program_sync(std::function<void()> fn);
bool producer_loaded();
```

`publish()` registers a `TensorView` as `live:<name>` for sandboxed GPU derive programs without a host copy, and `unpublish()` removes that name. `enable_programs()` and `enable_interventions()` toggle wire capability flags on `Session`. `set_pre_program_sync()` registers a callback that `Session::step()` calls before GPU passes run, such as `torch::mps::commit()` on Apple Silicon MPS. `producer_loaded()` returns `true` only after `libcaliper_producer.dylib` loads on demand.

On Linux, `libcaliper_cpp.so` sends CPU and CUDA views over headless network sessions (`caliper::Session::serve()` and `connect()`). CUDA tensors synchronize when `libcaliper_cpp.so` copies them into host wire buffers for subscribed viewers. Attach Caliper App on macOS (`caliper --url`) or Caliper Web to a remote Linux session over SSH port forwarding (`ssh -L`). `Caliper::Embed` targets macOS and Windows, and `libcaliper_producer.dylib` targets macOS only, so `producer_loaded()` stays `false` on Linux.
