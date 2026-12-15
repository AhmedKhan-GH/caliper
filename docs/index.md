# Overview

Caliper produces live visualizations of machine learning models and draws tensors directly from GPU memory while a model runs. People who train, debug, and interpret models use Caliper to watch live training runs and inspect model internals. They can also pause a run, intervene in the model, and build their own instruments, with an agent if they want. Caliper Py adds live tensor views, run control, and model interpretability to scripts and notebooks while training keeps full speed. Caliper App opens instruments and draws live runs on the desktop, while Caliper Web shows live streams and replays in a browser. Agents inspect runs and edit instruments through the side chat, Caliper AI, or Caliper MCP, and Caliper App checks every change.

Caliper works through several interfaces: the desktop app and the browser, libraries for Python, C++ and JavaScript, and interfaces for agents and tools. The [Interfaces](https://sternbild-org.github.io/caliper/interfaces/) page lists every one with its documentation.

A training script calls `caliper.show()`, `caliper.points()`, `caliper.series()`, `caliper.histogram()`, and `caliper.watch()` directly on model tensors. Each call captures a snapshot at a bounded rate while the script keeps full speed.

This repository builds Caliper `0.1.0`. The build also has these technical versions:

- Caliper SDK `0.3.0`.
- Instrument ABI epoch `4`.
- Host compatibility version `0.6.0`. The `[compat].min_host` key of an instrument manifest checks this version, not the Caliper version.
- Caliper Py `0.1.0`.

```mermaid
flowchart LR
    script["Training Script"] -->|view calls| pkg["Caliper Py"]
    pkg -->|shared memory| app["Caliper App"]
    pkg -->|stream| hub["caliper serve"]
    hub -->|stream| web["Caliper Web"]
    app -->|opens| instruments["Instruments"]
    builder["Builder"] -->|commands| app
    agents["Agents"] -->|commands| app
```

## Instruments

An **Instrument** is the single concept for anything Caliper App opens. An instrument written in C++ builds against Caliper SDK (`caliper-sdk`), loads through Instrument ABI, and draws UI with ImGui and ImPlot. An instrument written as a TOML blueprint with `caliper_blueprint = 4` declares sources, panels, controls, and sandboxed WGSL pieces without native code.

Both forms open in the same workspace and attach to a live model run or inspect saved data. The builder assembles an instrument from live sources and panels by hand. Agents also create and edit instruments through the side chat, Caliper AI (`caliper-agent`), Caliper MCP (`caliper-mcp`), and Caliper API.

## Backends

Caliper draws GPU tensors on native desktop backends and streams live views from headless Linux hosts. On macOS, Metal reads PyTorch MPS buffers directly in place without a CPU round trip. On Windows, Vulkan receives CUDA tensor updates straight into device images. On Linux `aarch64`, headless CUDA streaming sends snapshots over `caliper._netio` and `libcaliper_cpp.so` to Caliper App or Caliper Web. In a web browser, Caliper JS draws snapshots with WebGPU when available and Canvas 2D otherwise.

Caliper App provides no native fallback renderer. When neither Metal nor Vulkan starts, the app refuses with the backend name and cause ([No Fallback Renderer](instruments/rendering.md#no-fallback-renderer)). The app reports the active transfer path on every image and claims zero-copy only when that path ran ([Rendering](instruments/rendering.md)).

## Entry Points

Developers who arrive from GitHub can start at [Getting Started](introduction/getting-started.md) for installation, a first live run, a first instrument, and the documentation map. Other readers pick a path from the table below based on their goal. [Installation](introduction/installation.md) covers the macOS install script, disk image, `caliper setup`, `caliper demo`, the Linux CUDA wheel, and source builds.

| Goal | Page | Scope |
|---|---|---|
| Install and run a first example | [Getting Started](introduction/getting-started.md) | macOS install, first Python live run, first instrument, and doc map |
| Watch a recorded run in the browser | [First Look](introduction/first-look.md) | Live replay of the first MNIST training epoch with step controls |
| Install or build Caliper | [Installation](introduction/installation.md) | macOS script and disk image, `caliper setup`, `caliper demo`, Linux CUDA wheel, and source builds |
| Understand the layers and rules | [Architecture](introduction/architecture.md) | Downward dependency rule, frame loop, and the Caliper C++ view part |
| Stream tensors from PyTorch | [Caliper Py](python/index.md) | View calls, live sessions, notebooks, and Caliper Web |
| Display live runs or replays in a browser | [Caliper JS](web/index.md) | Custom elements, static replays, `caliper serve`, and WebGPU |
| Stream from C++ or embed live views | [Caliper C++](cpp/index.md) | C++17 streaming, run control, embedded views, and C interface |
| Run the full MNIST workflow | [MNIST](examples/mnist.md) | Desktop, browser, notebook, and agent intervention runs |
| Build a C++ instrument | [Hello World](instruments/hello-world.md) | Minimal C++ instrument against Caliper SDK |
| Train MNIST inside a C++ instrument | [MNIST Example](instruments/mnist-example.md) | LibTorch C++ instrument with live views and controls |
| Read the C contract for instruments | [Instrument ABI](instruments/instrument-contract.md) | Lifecycle functions, manifest fields, and compatibility rules |

Core contributors start at [Development](development/index.md). Design proposals for unbuilt features stay in `design/` and do not appear on this site.
