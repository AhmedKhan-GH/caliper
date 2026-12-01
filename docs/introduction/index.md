---
kind: index
---

# Introduction

This section introduces Caliper to a reader for the first time. Caliper has two main surfaces for users who train models and inspect live tensors:

1. **Caliper App** is the native desktop application, paired with **Caliper Web** through `caliper serve`, that displays live model runs and opens instruments.
2. **Caliper Python** (`caliper`) is the package that user scripts import to send GPU and CPU tensors to the app without a training stall.

An **Instrument** is the unified concept for anything Caliper App opens. An instrument builds in C++ against Caliper Instrument SDK (`caliper-sdk`), or it is a TOML blueprint with `caliper_blueprint = 4`. Either form connects to a live run or inspects saved files. [Overview](../index.md) summarizes the product, backends, and entry points.

## First Steps

Readers can inspect a recorded run before any local build. [First Look](first-look.md) embeds a live replay of the first MNIST training epoch in the browser with step controls and a static fallback.

To run Caliper locally, follow [Installation](installation.md) for Caliper App and Caliper Python. Every platform requirement, build command, optional extra, and verification command lives on that page. After setup, [MNIST](../examples/mnist.md) runs the MNIST network from PyTorch across desktop, browser, notebook, and agent workflows.

## Layer Structure

[Architecture](architecture.md) explains how Caliper separates instruments from the runtime in Caliper App. Instruments sit at the top layer. An instrument written in C++ depends on Caliper Instrument SDK and a pinned UI stack of ImGui and ImPlot. Caliper App implements Caliper Instrument SDK, and Caliper Instrument SDK depends on nothing else in Caliper. Dependencies point down only.

```mermaid
flowchart TB
    instruments["Instruments"] -->|Instrument ABI calls| sdk["Caliper Instrument SDK"]
    instruments -->|ImGui calls| ui["UI Stack"]
    sdk -->|implemented by| host["Caliper App Host"]
    ui -->|contexts owned by| host
    host -->|libcaliper| embed["Caliper Embed"]
```

Four rules hold across every layer. An instrument written in C++ runs inside the Caliper App process through Instrument ABI. The app links no ML framework. Data flows one way, from tensors to pixels. When an internal transfer path is absent, the app falls back to a slower path and reports that path.

## Next Areas

Readers who stream tensors from PyTorch move to [Caliper Python](../python/index.md) and [MNIST](../examples/mnist.md). Developers who build C++ instruments start with [Hello World](../instruments/hello-world.md) for a minimal project or [MNIST Example](../instruments/mnist-example.md) for a LibTorch instrument.
