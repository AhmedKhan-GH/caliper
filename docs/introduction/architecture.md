---
kind: concept
---

# Architecture

Caliper separates instruments from the runtime in Caliper App through one downward dependency rule. An instrument written in C++ loads as a shared library through Instrument ABI. An instrument written as a blueprint runs from validated TOML text and sandboxed WGSL pieces. Contributors who need the full multi-process engine layout continue to [System Architecture](../development/system-architecture.md).

```mermaid
flowchart TB
    blueprint["Instruments Written as Blueprints"] -->|Declarative blueprints| host
    cpp["Instruments Written in C++"] -->|Instrument ABI calls| sdk["Caliper Instrument SDK"]
    cpp -->|ImGui and ImPlot calls| ui["UI Stack"]
    sdk -->|Implemented by| host
    ui -->|Contexts owned by| host
    subgraph host["Caliper App Host"]
        exe["caliper Executable"] -->|Links| embed["Caliper Embed"]
    end
```

Arrows point down only, from each layer to the layer that it depends on or implements.

## Components

The top layer holds instruments, and an instrument is anything Caliper App opens. An instrument written in C++ is a shared library beside a `<stem>.caliper.toml` manifest (`kind = "library"`). The app loads it at run time through [Instrument ABI](../instruments/instrument-contract.md). An instrument written as a blueprint (`caliper_blueprint = 4`) declares sources, panels, controls, and WGSL [Pieces](../agents/pieces.md) in TOML without native code. The repository includes two canonical examples written in C++: [Hello World](../instruments/hello-world.md) (`examples/hello_world/`) and [MNIST Example](../instruments/mnist-example.md) (`examples/mnist/`).

Caliper Instrument SDK is the `caliper-sdk` package for instruments written in C++. It holds Instrument ABI in `abi.h`, which an epoch versions, and the `CaliperTensor` type in `tensor.h`. It also provides the Arrow C interface in `arrow_c.h`, named C service tables in `services/*.h`, and C++ sugar headers in `caliper.hpp`. Adapter headers, the fixture host, and the CMake package with `caliper_add_instrument()` complete it. [Instrument ABI](../instruments/instrument-contract.md), [Tensor and Arrow Headers](../instruments/tensor-and-arrow-headers.md), and [Caliper Instrument SDK Package](../instruments/sdk-package.md) describe these parts.

The UI stack is a set of pinned libraries: ImGui, ImPlot, ImPlot3D, and ImGuiFileDialog. Caliper Instrument SDK ships them as sources, and instruments match the binary layout of Caliper App.

Caliper App consists of the `caliper` executable and Caliper Embed, which builds as static `libcaliper` and shared `caliper_embed`. It owns the window, frame loop, `HostRenderer`, instrument loader, blueprint runtime, and WGSL draw runtime. It also provides the service implementations, crash guard, and frame watchdog.

## Dependency Rule

Instruments written in C++ depend on Caliper Instrument SDK and the UI stack, while Caliper App implements Caliper Instrument SDK. Caliper Instrument SDK depends on nothing else in Caliper. Torch and DuckDB types stay out of every Caliper Instrument SDK header. `CaliperTensor` and Arrow C streams carry data across the boundary ([Compatibility and Epochs](../development/compatibility-and-epochs.md)).

Only `caliper.ui.v1` knows the UI toolkit or the renderer. Every other service describes data, such as tensors, tables, and files, and never an ImGui, Metal, or Vulkan type. A host with a different toolkit can thus reuse these services. Instrument ABI never names a graphics backend, and instruments written in C++ render only through ImGui and ImPlot. Textures cross the boundary as an opaque `CaliperTextureId`, and thus a renderer change causes no epoch bump ([Rendering](../instruments/rendering.md)). [`caliper.ui.v1`](../instruments/services/caliper-ui-v1.md) supplies the ImGui, ImPlot, and ImPlot3D contexts.

Instruments written as blueprints and WGSL [Pieces](../agents/pieces.md) depend on neither Instrument ABI nor native host headers. The builder validates each blueprint and checks every WGSL piece in the sandbox before pipeline compilation.

The repository holds all layers, but the core build compiles no instrument, and the `caliper` target depends on none. Each instrument written in C++ builds against the installed Caliper Instrument SDK with `find_package(caliper-sdk)` and `caliper_add_instrument()`, just as an external instrument does. [Caliper Instrument SDK Package](../instruments/sdk-package.md) lists the build options for in-tree instruments.

## Frame Loop

Caliper App owns the GLFW window, rendering backend, ImGui, ImPlot, and ImPlot3D contexts, and frame clock. In each frame, the app starts the ImGui frame, runs the active instrument with GPU results from background jobs, and swaps buffers. Instruments written in C++ never create windows and never call graphics backends directly. Metal on macOS and Vulkan on Windows serve as native backends with no fallback renderer. When neither backend starts, the app refuses with the renderer name and failure cause ([No Fallback Renderer](../instruments/rendering.md#no-fallback-renderer)).

The frame thread performs no I/O: no file access, no network call, no SQL query, and no store call. The cost of I/O changes with the machine and grows with session age. Thus a call that runs fast on one machine freezes the window on another.

Work that lasts more than 5 ms moves to a background thread. A `caliper.jobs.v1` job runs work that a user watches or cancels, while an instrument thread keeps internal state. A table that an instrument rebuilds several times each second for live display belongs in a DuckDB `TEMP` table. The persistent store holds data that a user saves on purpose and reads back. The frame watchdog in Caliper App flags any instrument that stalls the frame loop ([Trust Model](../instruments/trust-model.md)).

## Caliper Embed

Caliper Embed is Caliper App without the window, built as static `libcaliper` and packaged as shared `caliper_embed`. It holds the instrument loader, service registry, services, `HostRenderer`, tensor bridge, and live views behind a C interface. Thus another native program can operate the instrument canvas inside its own view. The `caliper` executable is the first embedder.

The embedder supplies a native view and input events, and `libcaliper` owns the instrument canvas end to end. The ImGui context, renderer, and tensor bridge all operate inside it. The embedder chrome wraps around the canvas and never paints instrument pixels. One canvas owner keeps Instrument ABI identical in every host.

An external program embeds the core through the `caliper-embed` package. [Caliper Embed Reference](../embed/embedding-api.md) gives the package layout and include roots, and [Program Embedding](../embed/program-embedding.md) builds an embedder against the package. `caliper_core_create` refuses a second live core in the same process, and external embedders avoid duplicate ML runtimes in one process.

## Design Decisions

Four rules hold across Caliper App, Caliper Instrument SDK, and every instrument.

### Instrument ABI in Process

Instruments written in C++ operate in the Caliper App process and call the app through Instrument ABI. They invoke plain C functions with optional [C++ Sugar](../instruments/cpp-sugar.md) and pass no C++ types across the boundary. An in-process instrument hands over a tensor without a copy, while the contract stays stable across compilers and standard libraries. The cost is that a native crash stops the app, and [Trust Model](../instruments/trust-model.md) shows how far the app contains faults. Users who want custom visuals without native binaries author instruments as TOML blueprints and WGSL [Pieces](../agents/pieces.md).

### No ML Framework in Caliper App

The `caliper` executable and `libcaliper` link neither LibTorch nor the CUDA toolkit. They hold no model weights, tokenizers, or sparse dictionaries. The tensor bridge talks to Metal and the CUDA driver directly. Stores use embedded DuckDB, while ML frameworks stay inside Python model runs or instruments written in C++ that need them. Thus Caliper App stays small and independent of framework versions.

### One-Way Data Flow

Data flows one way, from tensors to pixels. Tensors become textures or piece resources, and the renderer draws them without render-to-tensor readback. Instruments written in C++ cannot supply raw shaders and choose from fixed visual modes ([Rendering](../instruments/rendering.md#one-way-data-flow)). Custom GPU visuals use sandboxed WGSL [Pieces](../agents/pieces.md), whose derive passes read model tensors strictly read-only and never mutate training state. Both forms keep rendered images reproducible against reference outputs.

### Fallback Paths

An absent capability inside a backend falls back to a slower path that works, and Caliper App reports that fallback. This rule applies to internal transfer paths, such as CPU tensor staging, and never to the renderer itself ([No Fallback Renderer](../instruments/rendering.md#no-fallback-renderer)). The app never draws an incorrect image and never reports a false status line. It claims zero-copy only when the zero-copy path produced the image. Thus instruments operate reliably across hardware while users trust every reported metric.
