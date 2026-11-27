---
kind: concept
---

# Architecture

Caliper separates instruments from the host application through one downward dependency rule. Instruments written in C++ load as shared libraries through a frozen C ABI, while instruments written as specs and sandboxed WGSL pieces run as validated text data. Contributors who need the full multi-process engine layout can continue to [System Architecture](../development/system-architecture.md).

```mermaid
flowchart TB
    spec["Spec-Based Instruments and WGSL Pieces"] -->|Declarative specs| host
    instruments["C++ Instruments"] -->|C ABI calls| sdk["SDK"]
    instruments -->|ImGui and ImPlot calls| ui["UI Stack"]
    sdk -->|Implemented by| host
    ui -->|Contexts owned by| host
    subgraph host["Host"]
        exe["caliper Executable"] -->|Links| embed["Caliper Embed"]
    end
```

Arrows point down only, from each layer to the layer that it depends on or that implements it.

## Components

The top layer holds instruments. An instrument is anything that the Caliper app opens: an instrument written in C++ is a native shared library beside a `<stem>.caliper.toml` manifest (`kind = "library"`) that the host loads at run time through the [Instrument Contract](../instruments/instrument-contract.md), and an instrument written as a spec (`kind = "spec"`) describes sources, layouts, panels, controls, and sandboxed WGSL [Pieces](../agents/pieces.md) in TOML text without native code. The repository holds two canonical C++ instruments under `examples/`: `examples/hello_world/` and `examples/mnist/instrument/`.

The SDK is the `caliper-sdk` package for C++ instruments. It holds the frozen C entry ABI in `abi.h`, which an epoch versions, and the `CaliperTensor` interchange type in `tensor.h`. It also holds the Arrow C Data Interface in `arrow_c.h`, named C service tables in `services/*.h`, and header-only C++ sugar in `caliper.hpp`. Header-only adapters, the fixture host, and the CMake package with `caliper_add_instrument()` complete it. [Instrument Contract](../instruments/instrument-contract.md), [Tensor and Arrow Headers](../instruments/tensor-and-arrow-headers.md), and [SDK Package](../instruments/sdk-package.md) describe these parts.

The UI stack is a set of pinned libraries: ImGui, ImPlot, ImPlot3D, and ImGuiFileDialog. The SDK ships them as sources so C++ instruments match the host binary layout.

The host is the `caliper` executable and Caliper Embed, which builds as static `libcaliper` and shared `caliper_embed`. It owns the window, the frame loop, `HostRenderer`, the instrument loader, the spec runtime, and the WGSL draw runtime. It also provides the host service implementations, the crash guard, and the frame watchdog.

## Dependency Rule

C++ instruments depend on the SDK and the UI stack, and the host implements the SDK. The SDK depends on nothing else in Caliper. Torch and DuckDB types stay out of every SDK header. Instead, `CaliperTensor` and Arrow C streams carry data across the boundary ([Compatibility and Epochs](../development/compatibility-and-epochs.md)).

Only `caliper.ui.v1` knows the UI toolkit or the renderer. Every other service describes data, such as tensors, tables, and files, and never an ImGui, Metal, or Vulkan type. A host that draws with a different toolkit can thus reuse these services. The ABI never mentions a graphics API, and C++ instruments render only through ImGui and ImPlot. Textures cross the boundary as an opaque `CaliperTextureId`, and as a result a renderer change causes no epoch bump and no instrument rebuild ([Rendering](../instruments/rendering.md)). [`caliper.ui.v1`](../instruments/services/caliper-ui-v1.md) gives C++ instruments the ImGui, ImPlot, and ImPlot3D contexts.

Instruments written as specs and WGSL [Pieces](../agents/pieces.md) depend on neither the C ABI nor native host headers. The builder validates each spec and checks every WGSL piece in the sandbox before the host or producer compiles a pipeline.

The repository holds all layers, but the core build compiles no instrument, and the `caliper` target depends on none. Each C++ instrument builds against the installed SDK with `find_package(caliper-sdk)` and `caliper_add_instrument()`, exactly as an external instrument does. [SDK Package](../instruments/sdk-package.md) gives the build options for the in-tree instruments.

## Frame Loop

The host owns the GLFW window, the rendering backend, the ImGui, ImPlot, and ImPlot3D contexts, and the frame clock. In each frame, the host starts the ImGui frame, runs the active C++ instrument or spec page with GPU results from background jobs, and swaps buffers. C++ instruments never create windows and never call graphics APIs directly. Metal on macOS and Vulkan on Windows serve as the native backends, with no fallback renderer. When neither backend starts, the host refuses with the renderer name and failure reason ([No Fallback Renderer](../instruments/rendering.md#no-fallback-renderer)).

The frame thread performs no I/O: no file access, no network call, no SQL query, and no store call. The cost of I/O changes with the machine and grows with session age. Thus a call that runs fast on one machine freezes the window on another.

Work that lasts more than about 5 ms moves to a background thread. A `caliper.jobs.v1` job runs work that a user watches or cancels, while an instrument thread maintains instrument state. A table that an instrument rebuilds several times each second for live display belongs in a DuckDB `TEMP` table. The persistent store holds data that a user saves on purpose and reads back. The host watchdog flags instruments that stall the loop ([Trust Model](../instruments/trust-model.md)).

## Embedding

Caliper Embed is the host without the window, built as static `libcaliper` and packaged as shared `caliper_embed`. It holds the instrument loader, the service registry, the services, `HostRenderer`, the tensor bridge, and the live views behind a C interface. Thus another native program can operate the instrument canvas inside its own view. The `caliper` executable is the first embedder.

The embedder supplies a native view and input events, and `libcaliper` owns the instrument canvas end to end. The ImGui context, the renderer, and the tensor bridge all operate inside it. The embedder chrome wraps around the canvas and never paints instrument pixels. One canvas owner keeps the instrument contract identical in every host.

An external program embeds the core through the `caliper-embed` package. [Embedding API](../web/embedding-api.md) gives the package layout and include roots, and [Program Embedding](../web/program-embedding.md) builds an embedder against the package. `caliper_core_create` refuses a second live core in the same process, and external embedders avoid duplicate ML runtimes in one process.

## Design Decisions

Four rules hold across the host, the SDK, and all instruments.

### C ABI in Process

Instruments written in C++ operate in the host process and call it through a C ABI. They invoke plain C functions with optional header-only [C++ Sugar](../instruments/cpp-sugar.md) and pass no C++ types across the boundary. An in-process instrument can hand over a tensor without a copy, while the C ABI stays stable across compilers and standard libraries. The cost is that a native instrument crash can stop the host, and [Trust Model](../instruments/trust-model.md) shows how far the host contains faults. Users who want custom visuals without native binaries author instruments as specs and sandboxed WGSL [Pieces](../agents/pieces.md) instead.

### No ML Framework in the Host

The `caliper` executable and `libcaliper` link neither LibTorch nor the CUDA toolkit, and they hold no model weights, tokenizers, or sparse dictionaries. The tensor bridge talks to Metal and the CUDA driver directly. Stores use embedded DuckDB, while ML frameworks stay inside Python model runs or C++ instruments that require them. Thus the host stays small and independent of framework versions.

### One-Way Data Flow

Data flows one way, from tensors to pixels. Tensors become textures or piece resources, and the renderer draws them without render-to-tensor readback. C++ instruments cannot supply raw shaders and choose from fixed visual modes ([Rendering](../instruments/rendering.md#one-way-data-flow)). Custom GPU visuals use sandboxed WGSL [Pieces](../agents/pieces.md), whose derive passes read model tensors strictly read-only and never mutate training state. Both forms keep rendered images reproducible against reference outputs.

### Fallback Paths

An absent capability inside a backend falls back to a slower path that works, and the host reports that fallback. This rule applies to internal transfer paths, such as CPU tensor staging, and never to the renderer itself, which has no fallback ([No Fallback Renderer](../instruments/rendering.md#no-fallback-renderer)). The host never draws an incorrect image and never reports a false status line. It claims zero-copy only when the zero-copy path produced the image. Thus instruments operate reliably across hardware while users trust every reported metric.
