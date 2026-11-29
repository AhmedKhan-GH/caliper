---
kind: procedure
---

# Recording Replay

`<caliper-replay>` replays a recorded Caliper run (`.calrec`) in a browser with no Python process and no server. It fetches the recording and WebAssembly views relative to the page and renders each view through WebGPU. When WebGPU or the module is unavailable, it shows a static screenshot instead. [First Look](../introduction/first-look.md) shows a live instance on the MNIST recording.

```mermaid
flowchart LR
    rec["recording.calrec"] -->|fetch| replay["caliper-replay"]
    wasm["caliper-views.wasm"] -->|load| replay
    replay -->|WebGPU ready| grid["caliper-view Grid and Scrubber"]
    replay -->|no WebGPU or timeout| fallback["Notice and Fallback Image"]
```

## Recording File Format

A `.calrec` file holds concatenated binary frames of [Caliper Wire Protocol](../reference/wire-protocol.md) (`WELCOME`, `VIEWS`, `SNAPSHOT`, and `SERIES`). `ReplaySource` (`web/src/client/replay.ts`) parses those frames once, indexes snapshots by training step, and reconstructs series curves. It also computes one shared box across all 3-D point snapshots so the camera stays steady across steps.

When a view lacks a snapshot at a step, `ReplaySource` displays the latest recorded value at or before it. Static recordings are read-only, so viewer events never transmit over a network.

## Static Page Setup

Serve four asset groups from your web root over `https://` or loopback `http://` (`127.0.0.1` or `localhost`):

1. `web/docs-embed/caliper-replay.js` (registers `<caliper-replay>` and `<caliper-view>`).
2. Your `.calrec` file, such as `examples/mnist/recording/recording.calrec`.
3. The three WebAssembly files (`caliper-views-loader.js`, `caliper-views.js`, and `caliper-views.wasm`), built with `python3 scripts/build_wasm.py` or fetched with `python3 scripts/fetch_wasm.py`.
4. A fallback screenshot PNG, such as `web/docs-embed/mnist-fallback.png`.

Add the module script and element to your HTML page:

```html
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>MNIST Replay</title>
  <script type="module" src="./caliper-replay.js"></script>
</head>
<body>
  <caliper-replay
    src="./mnist/recording.calrec"
    views="conv1.act,embedding,loss,accuracy,conv1.filters,fc1.weight.hist"
    wasm-base="./wasm/"
    fallback="./mnist/fallback.png"
    alt="First epoch of MNIST training in Caliper"
    step="first"
    height="260"
  ></caliper-replay>
</body>
</html>
```

Without `views`, `<caliper-replay>` renders every supported view that the recording declares, in recording order. `step` accepts `first` (default), `last`, or a numeric step value. `height` sets each view plate height in CSS pixels (default `280`, minimum `160`).

## Playback Controls and API

When a recording holds more than one step, `<caliper-replay>` displays a transport bar. The bar provides Play or Pause, Reset, a step slider, and the current step label. Play advances one recorded step per display frame and stops at the final step. Reset pauses playback, returns to the first step, and resets each view's camera, axes, and selection.

You can also drive playback from JavaScript:

```js
const el = document.querySelector('caliper-replay');
el.play();
el.pause();
el.seekStep(50);
el.seekIndex(0);
el.reset();
```

`el.source` returns the active `ReplaySource` instance once live mode starts, or `null` otherwise. `el.debugState()` returns read-only diagnostics: `mode` (`loading`, `live`, or `fallback`), `reason`, `steps`, `stepIndex`, `currentStep`, `playing`, `readyMs`, and plate states.

## Fallback Handling

Before `<caliper-replay>` fetches the recording or WebAssembly bundle, it checks `navigator.gpu.requestAdapter()`. If WebGPU or the WebAssembly module cannot run, the element switches to fallback mode instead of an empty box. It also falls back if any plate fails to report ready within 30 seconds of visible page time.

In fallback mode, `<caliper-replay>` displays a clear notice above the `fallback` image (or the notice alone when `fallback` is unset). Set `fallback-text` to replace the default notice text.

| Fallback Reason | Cause |
|---|---|
| `insecure-context` | Page is not served over HTTPS or localhost. |
| `no-webgpu` | Browser exposes no `navigator.gpu`. |
| `no-adapter` | Browser exposes `navigator.gpu` but returns no adapter. |
| `wasm-unavailable` | Loader or `.wasm` bundle failed to load from `wasm-base`. |
| `wasm-ready-timeout` | One or more plates did not finish first-frame startup within 30 seconds of visible time. |
| `wasm-mount-failed` | A plate fell off the WebAssembly renderer. |
| `empty-recording` | Recording parsed with zero declared views. |
| `no-supported-views` | No requested view matched a kind supported by `CALIPER_VIEWS_KINDS`. |

## Single-View Replay

`<caliper-view>` also accepts a `.calrec` URL directly in `src` (with optional `wasm-base` and `no-scrubber` attributes):

```html
<script type="module" src="./caliper-view.js"></script>
<caliper-view src="./mnist/recording.calrec" wasm-base="./wasm/" view="conv1.filters" height="280"></caliper-view>
```

When `<caliper-view>` loads a multi-step recording without `no-scrubber`, it adds its own Play button and step slider below the plot. Multiple `<caliper-view>` elements with the same `.calrec` URL share one `ReplaySource` instance. Unlike `<caliper-replay>`, `<caliper-view>` falls back to Canvas 2D when WebGPU is absent (except for `scene` views).

## MkDocs Documentation Hook

This documentation site serves `<caliper-replay>` assets through `docs-theme/hooks/replay_assets.py`. That hook registers `web/docs-embed/caliper-replay.js`, `examples/mnist/recording/recording.calrec`, `web/docs-embed/mnist-fallback.png`, and any WebAssembly views found in `CALIPER_WASM_DIR` or `python/caliper/_web/` under `assets/caliper-replay/`.
