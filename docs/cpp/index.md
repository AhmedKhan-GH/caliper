# Caliper C++

Caliper C++ brings live tensor views, run control, 3-D scenes, and native embedded views to native programs. A C++17 program links `Caliper::Caliper` to stream tensors, metrics, and controls with no GPU or window dependency. A program links `Caliper::Embed` (C++17 RAII wrapper) or `caliper::embed` (shared C library) when it also draws live views and instruments inside its own window or offscreen canvas.

The C interface of the view part (`caliper/embed.h`, `caliper/live.h`, and `caliper/live_views.h`) exposes a stable C ABI with no C++ types in its signatures. As a result, it also works from Swift, Rust, or any language that can call C.

Caliper C++ stays separate from [Caliper SDK](../instruments/sdk-package.md) (`caliper-sdk`). Caliper SDK builds loadable library instruments that run inside Caliper App through [Instrument ABI](../instruments/instrument-contract.md). Caliper C++ instruments external applications and embeds Caliper views inside native hosts.

Install the `Caliper` CMake package (`0.1.0`) with `cmake --install <build> --prefix <prefix> --component cpp`. External projects then discover `Caliper::Caliper` with `find_package(Caliper 0.1.0 CONFIG REQUIRED)` or `Caliper::Embed` with `find_package(Caliper 0.1.0 CONFIG REQUIRED COMPONENTS Embed)`. To embed only the shared C view library from C, Swift, or Rust, install `--component embed` and link `caliper::embed` with `find_package(caliper-embed 2.0 CONFIG REQUIRED)`.

## Architecture

Every call on `caliper::Session` accepts a `caliper::TensorView` and delivers snapshots across all active transports. A local live session writes into POSIX shared memory on macOS. A network transport speaks Caliper Net wire protocol 3.2 over loopback WebSocket. A native program can also attach `caliper::embed::Core` (or `CaliperCore*` in C) to a live session or push tensors into an in-process canvas.

```mermaid
flowchart LR
    prog["Native Program (Caliper::Caliper)"] -->|POSIX shared memory| app["Caliper App or Caliper Viewer"]
    prog -->|WebSocket 3.2| web["Caliper Web or Caliper App"]
    prog -->|WebSocket 3.2| hub["Hub (caliper serve)"]
    hub -->|WebSocket 3.2| web
    web -->|controls and programs| prog
    prog -->|in-process or stream| embed["Native View (Caliper::Embed or caliper::embed)"]
    embed -->|Metal or Vulkan| view["NSView, HWND, or Offscreen Target"]
    embed -->|loads| inst["Instrument"]
```

With no viewer attached, a view call skips network snapshot work and returns without a wait. Optional headers add LibTorch support (`<caliper/torch.hpp>`) and C++17 RAII wrappers for embedded canvases (`<caliper/embed.hpp>`). On macOS, `libcaliper_cpp` loads `libcaliper_producer.dylib` on demand only when a viewer sends a GPU program.

On Linux, CMake builds `libcaliper_cpp.so` for headless network sessions (`caliper::Session::serve()` and `connect()`) and CUDA tensor sends. Remote Linux sessions bridge to Caliper App on macOS (`caliper --url`) or Caliper Web through SSH port forwarding (`ssh -L`). `Caliper::Embed` builds on macOS and Windows, while `libcaliper_producer.dylib` builds on macOS only. Neither target runs on Linux.

## View Part Runtime Boundary

The Caliper C++ view part packages the runtime core (`libcaliper`) as one shared library (`libcaliper_embed.dylib` on macOS or `caliper_embed.dll` on Windows). It bundles `HostRenderer`, Dear ImGui, ImPlot, DuckDB, GLFW, the instrument loader, and the tensor bridge behind exported C symbols only. Metal runs on macOS and Vulkan runs on Windows. Linux omits `Caliper::Embed` and `libcaliper_embed` and supports headless network streaming through `libcaliper_cpp.so`.

An embedding program owns the process event loop and native window handle (`NSView*` or `HWND`), and it drives one frame per tick. The view part owns the instrument canvas, ImGui context, crash guard, and host services (metrics, jobs, data, and artifacts). One process holds at most one live `CaliperCore` at a time, and one core holds one attached canvas.

The `caliper` executable of Caliper App is the first embedder of `libcaliper`. Caliper Py also links `libcaliper` inside its torch-free native extensions (`caliper._native` and `caliper._live`), so Python loads its own PyTorch runtime beside the core.

## Concepts

The concept pages explain the target layout, transports, zero-copy tensor views, run control, and embedded canvases:

- [Package Components](package-components.md): Boundaries between `Caliper::Caliper`, `Caliper::Embed`, `caliper::embed`, `<caliper/torch.hpp>`, and Caliper SDK.
- [Live Sessions](live-streaming.md): `Session` and `default_session()`, POSIX shared memory on macOS, slot rings, and non-wait writes.
- [Zero-Copy Tensors](zero-copy-tensors.md): `TensorView` factories for CPU and Metal buffers, `caliper::from_torch`, and lazy GPU derive programs.
- [Network Streaming](network-streaming.md): Caliper Net wire protocol 3.2 over WebSocket, direct servers, hub links, latest-wins snapshots, and series history.
- [Run Control](run-control.md): `step()` checkpoints, `pause()` and `resume()`, `ParamHandle<T>`, `ActionHandle`, `ItemSpace`, and pause route lifetime.
- [Embedded Views](embedded-views.md): In-process canvases through `caliper::embed::Core`, native windows, offscreen targets, and PNG export.

## Guides

Each guide shows one focused task with verified C++17, C, and CMake examples:

- [CMake Setup](cmake-setup.md): Install `--component cpp` (`Caliper` `0.1.0`), link `Caliper::Caliper`, `Caliper::Embed`, optional LibTorch, and the standalone `caliper-embed` package.
- [Tensor Views](tensor-views.md): Publish heatmaps, scalar series, point clouds, and histograms from CPU, Metal, or CUDA tensors.
- [Model Watching](model-watching.md): Attach `caliper::watch()` to a LibTorch module and optimizer with one line.
- [Network Streams](stream-links.md): Start a loopback server with `serve()` or connect to a `caliper serve` hub with `connect()`.
- [Program Control](program-control.md): Add checkpoints, live parameters, actions, pauses, and linked selections to a C++ loop.
- [Window and Offscreen Views](embed-views.md): Attach a native window or offscreen target with `caliper::embed::Core` and save PNG files.
- [Program Embedding](program-embedding.md): Install `caliper-embed`, build `examples/embed_host` outside this repository, and run an instrument offscreen through the C interface.
- [Package Linking](linking.md): Install `--component embed`, link `caliper::embed` with CMake, check library versions, set rpath or DLL placement, and build without LibTorch.
- [Core Frame Loop](frame-loop.md): Drive the five-call C lifecycle, attach `NSView*` or `HWND`, translate input events, set callbacks, draw tensor views, and poll live sessions.
- [Windowless Mode](windowless-mode.md): Attach a `CALIPER_CANVAS_OFFSCREEN` target with no window, read back RGBA8 pixels, and verify headless runs with `examples/embed_host`.
- [Host Services](host-services.md): Retrieve process-static service tables through `caliper_core_get_service()`, follow thread rules, run background jobs, query metrics, and store artifacts.

## Reference

The reference pages document every public C++17 and C header, class, option struct, and function in Caliper C++:

- [Caliper C++ Reference](caliper-cpp-api.md): Constants, dtypes, `Device`, `TensorView`, colormaps, and thread rules.
- [View and Data Calls](view-calls.md): `show`, `points`, `series`, `histogram`, `offer`, `update_source`, `set_data_view`, and `publish`.
- [Session and Transport Calls](transport-calls.md): `Session`, `default_session`, `open_local`, `serve`, `connect`, and status queries.
- [Run Control Calls](run-control-calls.md): `step`, `pause`, `resume`, `param`, `action`, `items`, and handle types.
- [Scene Calls](scene-calls.md): `Scene` geometry primitives, cameras, transforms, class tables, and clears.
- [LibTorch Adapter Calls](torch-calls.md): `from_torch`, `torch::Tensor` overloads, `WatchOptions`, `watch`, and `WatchHandle`.
- [Embed Component Calls](embed-calls.md): `caliper::embed::Core`, `RgbaImage`, option structs, and standalone PNG helpers.
- [Caliper C++ View Part Reference](embedding-api.md): Complete C function, type, constant, and version contract for `include/caliper/embed.h`, `include/caliper/live_views.h`, and `include/caliper/live.h`, plus `caliper-embed` layout and torch-free builds.
- [Service Catalog](../instruments/services/service-catalog.md): Function tables and semantics for every service ID returned by `caliper_core_get_service()`.
- [Compatibility and Epochs](../development/compatibility-and-epochs.md): Instrument ABI epoch checks, UI-stack hash verification, and discovery search order.
