---
kind: reference
figure: none
---

# Scene Calls

`caliper::Scene` logs 3-D and 2-D entity hierarchies over the Caliper Net wire protocol 3.2 in piece form ([Caliper Net 3.2](../reference/wire-protocol-3-2.md#piece-form)). Scenes travel on network transports (`serve()` and `connect()`) and retain state for late subscribers.

## Scene Creation and Inspection

```cpp
Scene scene(const std::string& name = "scene", const SceneOptions& opts = {});
Scene scene(const std::string& name, bool is_3d);
```

Both overloads exist on `Session` and as free functions on `default_session()`. A call that names a non-scene view throws `std::invalid_argument`.

| Field in `SceneOptions` | Type | Default | Purpose |
|---|---|---|---|
| `is_3d` | `bool` | `true` | `true` for 3-D scenes, `false` for 2-D scenes |
| `up` | `std::string` | empty | Up axis (`"+y"` for 3-D and `"-y"` for 2-D when empty) |
| `units` | `std::string` | `"m"` | Scale-bar unit string |
| `rate_hz` | `std::optional<double>` | unset | Default batch rate limit in Hz (defaults to `60.0`) |
| `view_camera_json` | `std::string` | empty | JSON object for the initial camera pose |

`Scene` provides `name()`, `is_3d()`, `watched()` (`true` while at least one viewer subscribes), and `explicit operator bool()`.

## Geometry Primitives

Each method logs one part at entity `path` (empty string targets the scene root) and packs 3.2 piece resources split at 8 MiB. It returns `true` when accepted, or `false` if dropped by rate limit or removed scene:

```cpp
bool Scene::boxes(const std::string& path, const TensorView& centers,
                  const TensorView& half_sizes, const SceneBoxesOptions& opts = {});
bool Scene::points(const std::string& path, const TensorView& positions,
                   const ScenePointsOptions& opts = {});
bool Scene::lines(const std::string& path, const TensorView& positions,
                  const SceneLinesOptions& opts = {});
bool Scene::arrows(const std::string& path, const TensorView& origins,
                   const TensorView& vectors, const SceneArrowsOptions& opts = {});
bool Scene::mesh(const std::string& path, const TensorView& positions,
                 const SceneMeshOptions& opts = {});
bool Scene::image(const std::string& path, const TensorView& pixels,
                  const SceneImageOptions& opts = {});
bool Scene::depth(const std::string& path, const TensorView& pixels,
                  const SceneDepthOptions& opts = {});
bool Scene::segmentation(const std::string& path, const TensorView& pixels,
                         const SceneSegmentationOptions& opts = {});
```

Static batches (`is_static = true`) bypass rate limits and persist across non-static clears.

| Option Struct | Fields and Defaults |
|---|---|
| `SceneBoxesOptions` | `rotations`, `colors`, `color` (`std::array<uint8_t, 4>`), `class_ids`, `labels` (`std::vector<std::string>`), `fill = false`, `width`, `is_static = false`, `rate_hz` |
| `ScenePointsOptions` | `colors`, `values`, `class_ids`, `radii`, `color`, `radius`, `labels`, `cmap = "viridis"`, `vmin`, `vmax`, `is_static = false`, `rate_hz` |
| `SceneLinesOptions` | `mode = "segments"`, `strip_lengths`, `indices`, `colors`, `values`, `color_per`, `color`, `width`, `cmap = "viridis"`, `vmin`, `vmax`, `is_static = false`, `rate_hz` |
| `SceneArrowsOptions` | `colors`, `values`, `color`, `width`, `cmap = "viridis"`, `vmin`, `vmax`, `is_static = false`, `rate_hz` |
| `SceneMeshOptions` | `indices`, `normals`, `colors`, `values`, `uvs`, `texture`, `color`, `cmap = "viridis"`, `vmin`, `vmax`, `is_static = false`, `rate_hz` |
| `SceneImageOptions` | `opacity = 1.0`, `is_static = false`, `rate_hz` |
| `SceneDepthOptions` | `scale`, `cloud = false`, `cmap = "viridis"`, `vmin`, `vmax`, `is_static = false`, `rate_hz` |
| `SceneSegmentationOptions` | `opacity = 0.6`, `is_static = false`, `rate_hz` |

Every optional tensor field above uses `std::optional<TensorView>`, optional colors use `std::optional<std::array<uint8_t, 4>>`, and optional scalars use `std::optional<double>`.

## Cameras, Transforms, Classes, and Clears

```cpp
bool Scene::camera(const std::string& path, const SceneCameraOptions& opts);
bool Scene::transform(const std::string& path, const std::array<float, 16>& col_major_4x4,
                      bool is_static = false);
bool Scene::classes(const std::vector<SceneClassEntry>& entries, bool is_static = false);
bool Scene::clear(const std::string& path = "", bool recursive = true, bool is_static = false);
```

- `camera()` places a pinhole camera at `path`. Child entities under `path` live in the 2-D pixel space of that camera.
- `transform()` sets the column-major 4x4 affine transform of the entity. Throws `std::invalid_argument` if `path` is empty.
- `classes()` publishes the sorted class table (`SceneClassEntry` holds `int32_t id = 0`, `std::string label`, and `std::optional<std::array<uint8_t, 4>> color`). Entries with no explicit color pick from a 16-entry palette by `id % 16`.
- `clear()` removes entities at `path` (and descendants when `recursive` is `true`). Static items stay unless `is_static` is `true`.

| Field in `SceneCameraOptions` | Type | Default | Purpose |
|---|---|---|---|
| `fx`, `fy`, `cx`, `cy` | `double` | `0.0` | Pinhole focal lengths and principal point in pixels |
| `width`, `height` | `int` | `0` | Sensor dimensions in pixels |
| `convention` | `std::string` | `"rdf"` | Camera coordinate convention |
| `plane_distance` | `std::optional<double>` | unset | Optional image plane distance in scene units |
| `is_static` | `bool` | `false` | Retain camera across non-static clears |
