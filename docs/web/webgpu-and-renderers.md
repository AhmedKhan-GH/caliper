---
kind: concept
---

# WebGPU and Renderers

Caliper JS provides two renderers inside `<caliper-view>`: native Caliper views compiled to WebAssembly with WebGPU, and TypeScript views that draw with Canvas 2D. One page can mix both renderers across different views, while the header, gestures, linked selection, and DOM events stay identical.

```mermaid
flowchart TD
    el["caliper-view"] --> check{"renderer attribute and kind"}
    check -->|"ts, multi-series, or custom source"| c2d["TypeScript Canvas 2D"]
    check -->|"auto or wasm"| loader{"loader lists kind and WebGPU ready"}
    loader -->|"yes and mount succeeds"| wasm["WebAssembly Views on WebGPU"]
    loader -->|"no or mount fails"| scene{"kind is scene"}
    scene -->|"yes"| notice["WebGPU Notice"]
    scene -->|"no"| c2d
```

## Two Browser Renderers

The WebAssembly module (`web/wasm/`) compiles Caliper's C++ live-view code, Dear ImGui, ImPlot, the scene core, and the graphics layer with Emscripten (`emdawnwebgpu`). Behind `HostRenderer`, `src/host/renderer/webgpu_renderer.cpp` and `src/host/renderer/webgpu_backend.cpp` draw through standard `webgpu.h`. These compiled views are the only WebGPU code in Caliper JS.

The TypeScript views inside `web/src/views/` draw heatmaps, images, point clouds, series, and histograms on HTML Canvas 2D. They contain no WebGPU code. Because the WebAssembly views share source code with Caliper App, they use the same fonts, color tokens, and plot layout. Those faces are IBM Plex Sans Condensed and Source Code Pro.

## Renderer Selection

`<caliper-view>` selects a renderer once the view kind is known from the `kind` attribute or from the stream's `VIEWS` message. The element supports three modes through its `renderer` attribute:

| Mode | Behavior |
|---|---|
| `auto` (default) | Uses the WebAssembly views when the server provides `caliper-views-loader.js`, `CALIPER_VIEWS_KINDS` includes the view kind, and `navigator.gpu.requestAdapter()` returns an adapter. |
| `wasm` | Attempts the WebAssembly views for any kind in `CALIPER_VIEWS_KINDS` and skips the adapter availability check. |
| `ts` | Always uses the TypeScript Canvas 2D views. |

`<caliper-view>` uses the TypeScript Canvas 2D views when `renderer="ts"` or when several series share one plate (such as `view="loss,val_loss"`). It also uses Canvas 2D when a caller sets a custom non-replay `source` property or when WebAssembly mount fails.

Only the WebAssembly views draw `scene` views (Caliper Net wire protocol 3.2). When a browser lacks WebGPU or the server lacks the WebAssembly files, a `scene` plate displays a notice instead of a blank canvas.

## WebGPU Rendering Paths

Three WebGPU constraints shape the WebAssembly renderer while visual parity with Metal and Vulkan stays intact:

- **Byte-exact WGSL colormaps.** WGSL allows up to 2.5 ULP division error and omits `isnan`. For heatmaps, the CPU computes 255 exact float thresholds against `map_f32_to_rgba8` with binary search. The WGSL compute shader (`kColormap` in `src/host/renderer/webgpu_programs.h`) then counts threshold crossings with eight float comparisons. It tests NaN bits directly, and thus matches the CPU reference byte for byte.
- **Instanced quad points.** WebGPU draws point primitives at one pixel. The points view draws each point as an instanced quad through `points@1` in the scene core. In 3-D, it applies depth test, size attenuation, and distance fade. Positions and values travel in instance-step vertex buffers so points also render in WebGPU compatibility mode.
- **Per-mount instances with shared compilation.** `caliper-views-loader.js` fetches and compiles `caliper-views.wasm` once per `assetBase` URL and shares the compiled module across every mount on the page. Each mount creates its own canvas, WebGPU device, heap, and WebSocket inside the target container, even inside a Shadow DOM root.

## Memory and Limits

Each WebAssembly mount starts with a 16 MiB linear heap and grows on demand up to 2 GiB. That limit covers 512 MiB of retained piece resources and two resource assemblies of up to 256 MiB each, plus pick copies and frame decode. The module keeps the newest resource versions with no step history, and each series holds its newest 65,536 values in a fixed ring.

The graphics layer reuses released power-of-two GPU buffers across snapshots and destroys replaced textures after the last submit finishes. Pointer, wheel, keyboard, and focus listeners attach to each mount's canvas and scale its pixel store by device pixel ratio. Clipboard, multi-touch, and screen-reader hooks do not connect to the WebAssembly canvas.

## Package Bundles and Builds

Caliper JS ships two sets of browser files under `python/caliper/_web/` (and `web/docs-embed/` for documentation replays):

| File | Source | Purpose |
|---|---|---|
| `caliper-view.js` | `web/src/index.ts` | Registers `<caliper-view>` and `<caliper-controls>`, and exports `connect`, `parseRecording`, and `ReplaySource`. |
| `caliper-widget.js` | `web/src/widget.ts` | `anywidget` module for `caliper.widget()`. |
| `caliper-controls-widget.js` | `web/src/controls-widget.ts` | `anywidget` module for `caliper.controls()`. |
| `index.html` | `web/src/page/` | Self-contained viewer page served by `caliper.serve()` and `caliper serve --assets`. |
| `blueprint.html` | `web/src/blueprint/` | Instrument page host served by Caliper App at `/v0/blueprint`. It requires the WebAssembly module and WebGPU. |
| `web/docs-embed/caliper-replay.js` | `web/src/docs-embed.ts` | Registers `<caliper-replay>` and `<caliper-view>` for static `.calrec` pages. |
| `caliper-views-loader.js`, `caliper-views.js`, `caliper-views.wasm` | `web/wasm/` | WebAssembly views on WebGPU, built with Emscripten (`web/wasm/emscripten-version.txt`). The instrument page requires these files. |

In a source checkout, rebuild the TypeScript bundles with `scripts/build_web.py` (requires Node.js and npm) and verify checked-in copies with `--check`:

```sh
python3 scripts/build_web.py
python3 scripts/build_web.py --check --no-install
```

Build the WebAssembly views with the pinned Emscripten release, or fetch the CI build into `python/caliper/_web/`:

```sh
python3 scripts/build_wasm.py
python3 scripts/fetch_wasm.py
```

Set `CALIPER_WEB_DIR` to point `caliper.serve()` or Caliper App at another folder of built assets, such as a local build output folder. The module uses no threads and no `SharedArrayBuffer`, so pages need no cross-origin isolation headers.
