# Overview

Caliper produces live visualizations of machine learning models and draws tensors directly from GPU memory while a model runs. People who train, debug, and interpret models use Caliper to watch live training runs and inspect model internals. They can also pause a run, intervene in the model, and build their own instruments, with an agent if they want. Caliper Python adds live tensor views, run control, and model interpretability to scripts and notebooks while training keeps full speed. Caliper App opens instruments and draws live runs on the desktop, while Caliper Web shows live streams and replays in a browser. Agents inspect runs and edit instruments through the side chat, Caliper Agent, or Caliper MCP, and Caliper App checks every change.

These parts work through two main surfaces:

1. **Caliper App** is the native desktop application, paired with **Caliper Web** through `caliper serve`, that displays live model runs and opens instruments.
2. **Caliper Python** (`caliper`) is the package that user scripts import to send GPU and CPU tensors to the app without a training stall.

A training script calls `caliper.show()`, `caliper.points()`, `caliper.series()`, `caliper.histogram()`, and `caliper.watch()` directly on model tensors. Each call captures a snapshot at a bounded rate while the script keeps full speed. This repository builds Caliper App `0.6.0`, Caliper Instrument SDK `0.3.0`, Instrument ABI epoch `4`, and Caliper Python `0.1.0`.

```mermaid
flowchart LR
    script["Training Script"] -->|view calls| pkg["Caliper Python"]
    pkg -->|shared memory| app["Caliper App"]
    pkg -->|stream| hub["caliper serve"]
    hub -->|stream| web["Caliper Web"]
    app -->|opens| instruments["Instruments"]
    builder["Builder"] -->|commands| app
    agents["Agents"] -->|commands| app
```

## Instruments

An **Instrument** is the single concept for anything Caliper App opens. An instrument written in C++ builds against Caliper Instrument SDK (`caliper-sdk`), loads through Instrument ABI, and draws UI with ImGui and ImPlot. An instrument written as a TOML blueprint with `caliper_blueprint = 4` declares sources, panels, controls, and sandboxed WGSL pieces without native code.

Both forms open in the same workspace and attach to a live model run or inspect saved data. The builder assembles an instrument from live sources and panels by hand. Agents also create and edit instruments through the side chat, Caliper Agent (`caliper-agent`), Caliper MCP (`caliper-mcp`), and Caliper HTTP API.

## Backends

Caliper draws GPU tensors on native backends. As a result, values reach the screen without a CPU round trip. On macOS, Metal reads PyTorch MPS buffers directly in place. On Windows, Vulkan receives CUDA tensor updates straight into device images. In a web browser, Caliper Web draws snapshots with WebGPU when available and Canvas 2D otherwise.

Caliper App provides no native fallback renderer. When neither Metal nor Vulkan starts, the app refuses with the backend name and cause ([No Fallback Renderer](instruments/rendering.md#no-fallback-renderer)). The app reports the active transfer path on every image and claims zero-copy only when that path ran ([Rendering](instruments/rendering.md)).

## Entry Points

Readers pick one path from the table below based on their goal. Every user installation command lives on [Installation](introduction/installation.md).

| Goal | Page | Scope |
|---|---|---|
| Watch a recorded run in the browser | [First Look](introduction/first-look.md) | Live replay of the first MNIST training epoch with step controls |
| Build Caliper App and Caliper Python | [Installation](introduction/installation.md) | Platform requirements, source builds, wheel extras, and checks |
| Understand the layers and rules | [Architecture](introduction/architecture.md) | Downward dependency rule, frame loop, and Caliper Embed |
| Stream tensors from PyTorch | [Caliper Python](python/index.md) | View calls, live sessions, notebooks, and Caliper Web |
| Display live runs or replays in a browser | [Caliper Web](web/index.md) | Custom elements, static replays, `caliper serve`, and WebGPU |
| Embed the core in a native program | [Caliper Embed](embed/index.md) | Shared library, C interface, frame loop, and host services |
| Run the full MNIST workflow | [MNIST](examples/mnist.md) | Desktop, browser, notebook, and agent intervention runs |
| Build a C++ instrument | [Hello World](instruments/hello-world.md) | Minimal C++ instrument against Caliper Instrument SDK |
| Train MNIST inside a C++ instrument | [MNIST Example](instruments/mnist-example.md) | LibTorch C++ instrument with live views and controls |
| Read the C contract for instruments | [Instrument ABI](instruments/instrument-contract.md) | Lifecycle functions, manifest fields, and compatibility rules |

Core contributors start at [Development](development/index.md). Design proposals for unbuilt features stay in `design/` and do not appear on this site.
