# What Caliper Is

Caliper has two parts for users who train models and build visual tools:

1. The **Caliper app** is the native desktop application, or Browser View through `caliper serve`, that displays live model runs and opens instruments.
2. The **`caliper` Python package** is the library that user scripts import to send GPU and CPU tensors to the app without a training stall.

A training script calls `caliper.show()`, `caliper.points()`, `caliper.series()`, `caliper.histogram()`, and `caliper.watch()` directly on model tensors. Each call captures a snapshot at a bounded rate while the script keeps full speed. This repository builds host `0.6.0`, Caliper SDK `0.3.0`, ABI epoch `4`, and the `caliper` Python package `0.1.0`.

```mermaid
flowchart LR
    script["Training Script"] -->|view calls| pkg["caliper Python Package"]
    pkg -->|shared memory| app["Caliper App"]
    pkg -->|stream| hub["caliper serve"]
    hub -->|stream| web["Browser View"]
    app -->|opens| instruments["Instruments"]
    builder["Builder"] -->|commands| app
    agents["Agents"] -->|commands| app
```

## Instruments

An **Instrument** is the single concept for anything the Caliper app opens. An instrument written in C++ builds against `caliper-sdk`, loads through a frozen C ABI, and draws UI with ImGui and ImPlot. An instrument written as a TOML blueprint with `caliper_blueprint = 3` declares sources, panels, controls, and sandboxed WGSL pieces without native code.

Both forms open in the same workspace and can attach to a live model run or inspect saved data. The builder assembles an instrument from live sources and panels by hand. Agents also create and edit instruments through the side chat, the widget agent, `caliper-mcp`, and the HTTP API.

## Backends

Caliper draws GPU tensors on native backends. As a result, values reach the screen without a CPU round trip. On macOS, Metal reads PyTorch MPS buffers directly in place. On Windows, Vulkan receives CUDA tensor updates straight into device images. In a web browser, Browser View draws snapshots with WebGPU when available and Canvas 2D otherwise.

Caliper provides no native fallback renderer. When neither Metal nor Vulkan starts, the host refuses with the backend name and cause ([No Fallback Renderer](instruments/rendering.md#no-fallback-renderer)). The host reports the active transfer path on every image and claims zero-copy only when that path ran ([Rendering](instruments/rendering.md)).

## Entry Points

Readers pick one path from the table below based on their goal. Every user installation command lives on [Installation](introduction/installation.md).

| Goal | Page | Scope |
|---|---|---|
| Watch a recorded run in the browser | [First Look](introduction/first-look.md) | Live replay of the first MNIST training epoch with step controls |
| Build the app and Python package | [Installation](introduction/installation.md) | Platform requirements, source builds, wheel extras, and checks |
| Understand the layers and rules | [Architecture](introduction/architecture.md) | Downward dependency rule, frame loop, and Caliper Embed |
| Stream tensors from PyTorch | [Python](python/index.md) | View calls, live sessions, notebooks, and Browser View |
| Run the full MNIST workflow | [MNIST](examples/mnist.md) | Desktop, browser, notebook, and agent intervention runs |
| Build a C++ instrument | [Hello World](instruments/hello-world.md) | Minimal C++ instrument against `caliper-sdk` |
| Train MNIST inside a C++ instrument | [MNIST Example](instruments/mnist-example.md) | LibTorch C++ instrument with live views and controls |

Developers who want the C ABI contract move to [Instrument Contract](instruments/instrument-contract.md). Native host integrators read [Embedding API](web/embedding-api.md) for Caliper Embed, and core contributors start at [Development](development/index.md). Design proposals for unbuilt features stay in `design/` and do not appear on this site.
