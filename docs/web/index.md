# Caliper Web

Caliper Web displays live model streams and recorded runs inside a web browser. It ships the browser package (`web/`) with three custom elements: `<caliper-view>`, `<caliper-controls>`, and `<caliper-replay>`. Use Caliper Web to watch a training script in a browser tab or embed live views in a custom page or notebook. You can also share a static recording with no server.

Caliper Web works beside Caliper App and Caliper Python. Caliper Python publishes reduced tensor snapshots and run controls from a training script over [Caliper Wire Protocol](../reference/wire-protocol.md). Caliper Web consumes those streams directly from `caliper.serve()` or through a `caliper serve` hub. Caliper App also serves a Caliper Web page at `/v0/blueprint` through [Caliper HTTP API](../agents/http-api.md#get-v0blueprint) to preview saved blueprint instruments in a browser.

```mermaid
flowchart LR
    script["Caliper Python Script"] -->|caliper.serve| page["Caliper Web Page"]
    script -->|caliper.connect| hub["caliper serve Hub"]
    hub -->|WebSocket stream| page
    rec["Recording (.calrec)"] -->|static fetch| replay["caliper-replay"]
    app["Caliper App"] -->|GET /v0/blueprint| bp["Blueprint Page"]
```

## Browser Architecture

Every view element draws snapshots that the producer already reduced on its compute device. The browser runs no model code and no tensor reduction. When a browser provides a WebGPU adapter and the server serves the WebAssembly view bundle, `<caliper-view>` draws with Caliper's own view layer compiled to WebAssembly. Otherwise, `<caliper-view>` draws heatmaps, images, point clouds, series, and histograms with Canvas 2D in TypeScript.

Header controls, gestures, linked selections, and DOM events stay identical across both renderers. Elements on one page with the same `src` share one WebSocket connection. When a connection drops, elements retry with exponential backoff from 0.5 seconds up to 30 seconds.

## Quickstart and Concepts

Start here to launch a live browser stream or understand the two browser renderers:

- [Caliper Web Quickstart](getting-started.md): Stream tensors from a Python script, open the viewer page, and verify a custom page end to end.
- [WebGPU and Renderers](webgpu-and-renderers.md): WebAssembly views on WebGPU, Canvas 2D fallback rules, WGSL colormaps, memory bounds, and asset builds.

## Guides

Each guide walks through one browser workflow with real commands and code:

- [Live View Pages](live-page-embed.md): Embed `<caliper-view>` and `<caliper-controls>` in a custom HTML page, listen for events, and serve assets with CORS headers.
- [Recording Replay](recording-replay.md): Replay static `.calrec` recordings with `<caliper-replay>`, configure fallback images, and host assets without a server.
- [Hub Streams](hub-streaming.md): Serve Caliper Web from `caliper serve`, connect multiple Python runs, inspect ended sessions, and preview blueprints from Caliper App.

## Reference

The element reference and protocol specifications document every attribute, method, event, and message:

- [Caliper Web Elements](browser-elements.md): Attributes, properties, methods, events, renderer selection, and reconnection rules for `<caliper-view>`, `<caliper-controls>`, and `<caliper-replay>`.
- [Caliper Wire Protocol](../reference/wire-protocol.md): Binary frame format, handshake checks, subscriptions, controls, and linked selections on `/v3/stream`.
- [Shot and Serve Commands](../reference/shot-and-serve-commands.md#caliper-serve): Command-line options and hub file layout for `caliper serve`.
- [Caliper HTTP API](../agents/http-api.md#get-v0blueprint): Browser preview routes (`/v0/blueprint` and `/v0/blueprint/{file}`) served by Caliper App.
