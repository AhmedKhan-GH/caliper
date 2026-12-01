# Caliper C++ View Part

The Caliper C++ view part packages the Caliper runtime core as a shared C library (`caliper/embed.h`). Another native program links it to draw instruments inside its own window or offscreen canvas. Use the Caliper C++ view part when your desktop application owns the process event loop and window chrome. Your program then runs instruments, tensor views, live sessions, and DuckDB services inside a view it supplies.

The Caliper C++ view part fits alongside Caliper App, Caliper Python, and Caliper SDK. The `caliper` executable of Caliper App is the first embedder of the same core (`libcaliper`). Caliper Python links `libcaliper` inside its torch-free native extensions (`caliper._native` and `caliper._live`) so Python can load its own PyTorch runtime beside the core. Caliper SDK (`caliper-sdk`) targets instrument authors with [Instrument ABI](../instruments/instrument-contract.md), while the Caliper C++ view part (`caliper-embed`) targets host developers on a separate include root (`include/caliper-embed`).

```mermaid
flowchart LR
    app["Native Program"] -->|C calls in embed.h| embed["Caliper C++ View Part"]
    embed -->|Metal or Vulkan| view["NSView, HWND, or Offscreen Target"]
    embed -->|loads| inst["Instrument"]
    app -->|caliper_core_get_service| svc["Metrics, Jobs, Data, Artifacts"]
```

## Runtime Boundary

An embedding program links one target, `caliper::embed`, which points to `libcaliper_embed.dylib` on macOS or `caliper_embed.dll` on Windows. The shared library bundles `HostRenderer`, Dear ImGui, ImPlot, DuckDB, GLFW, the instrument loader, and the tensor bridge behind exported C symbols only. Metal runs on macOS and Vulkan runs on Windows. As a result, the embedding program needs no ImGui, no renderer headers, and no LibTorch dependency. It also keeps its own third-party libraries separate from the core.

The embedding program owns the process event loop and native window handle (`NSView*` or `HWND`), and it calls `caliper_core_frame()` once per tick. The Caliper C++ view part owns the instrument canvas, ImGui context, crash guard, and service stores. One process holds at most one live `CaliperCore` at a time, and one core holds one attached canvas.

## Quickstart

Start with [Program Embedding](program-embedding.md) to install the `caliper-embed` package, build `examples/embed_host` outside this repository, and run an instrument offscreen from start to finish.

## Guides

Each guide covers one core integration task with verified code and commands:

- [Package Linking](linking.md): Build and install `--component embed`, link `caliper::embed` with CMake, verify header and library versions, configure rpath or DLL placement, and build without LibTorch.
- [Core Frame Loop](frame-loop.md): Drive the five-call lifecycle, attach `NSView*` or `HWND`, translate input events, configure callbacks, draw tensor views, and poll live sessions.
- [Windowless Mode](windowless-mode.md): Attach a `CALIPER_CANVAS_OFFSCREEN` target with no window, read back RGBA8 pixels, and verify headless runs with `examples/embed_host` and `caliper_embed_install`.
- [Host Services](host-services.md): Retrieve process-static service tables through `caliper_core_get_service()`, follow thread rules, submit background jobs, write and query metrics over Arrow C streams, and store artifacts.

## Reference

- [Caliper C++ View Part Reference](embedding-api.md): Complete C function, type, constant, and version contract for `include/caliper/embed.h`, `include/caliper/live_views.h`, and `include/caliper/live.h`, plus package layout and torch-free build options.
- [Service Catalog](../instruments/services/service-catalog.md): Function tables and semantics for every service ID returned by `caliper_core_get_service()`.
- [Compatibility and Epochs](../development/compatibility-and-epochs.md): Instrument ABI epoch checks, UI-stack hash verification, and discovery search order.
