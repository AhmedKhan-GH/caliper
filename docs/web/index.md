# Caliper Web and Caliper Embed

Caliper runs in two places beside Caliper App. Another native program shows instruments inside its own view through Caliper Embed. A web page displays live data from a training script through Caliper Web. This section covers both surfaces for host and web developers. It does not cover the desktop app itself.

```mermaid
flowchart LR
    host["Host Program"] -->|five calls per frame| core["Caliper Embed"]
    core -->|runs| instrument["Instrument"]
    script["Training Script"] -->|Caliper Wire Protocol| hub["Producer or Hub"]
    hub -->|WebSocket stream| elements["Caliper Web"]
    page["Web Page"] -->|contains| elements
```

## Caliper Embed

Caliper Embed is the framework core as a shared library with a small C interface. A host program links the `caliper-embed` package and creates one core. It attaches a native view or offscreen target, loads an instrument by manifest id, and pumps one frame from its own event loop. The core never owns the process loop. As a result, the embedding program needs no ImGui, no torch, and no renderer type. Metal runs on macOS, and Vulkan runs on Windows.

To start, build the package, link `caliper::embed` with CMake, check the library version, and run a first frame offscreen. [Program Embedding](program-embedding.md) shows each step. [Caliper Embed](embedding-api.md) holds the contract behind the calls, versions, and per-core settings.

## Caliper Web

Caliper Web (`web/`) defines two custom elements: `<caliper-view>` and `<caliper-controls>`. `<caliper-view>` draws one live view, and `<caliper-controls>` provides run controls and parameters. Both read a [Caliper Wire Protocol](../reference/wire-protocol.md) stream. Elements with the same `src` on one page share one WebSocket.

A view draws a heatmap, an image, points, a series, or a histogram. Where WebGPU gives an adapter, views compiled to WebAssembly draw the data. Otherwise, views written in TypeScript draw it. The header, gestures, and events stay identical across both renderers. The browser page of `caliper.serve()`, Caliper Python notebook widgets, and custom pages all use these elements. [Caliper Web Elements](browser-elements.md) lists every attribute.

## Approach Selection

Use Caliper Embed when a native program owns the window and runs instruments in it. Use Caliper Web when data comes from a training script and a page or notebook shows it. The two surfaces do not depend on each other. Both rely on the same rule: the producer computes each data view on its own device, and the consumer only draws what it receives.
