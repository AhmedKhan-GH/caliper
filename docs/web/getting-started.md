---
kind: procedure
---

# Caliper JS Quickstart

This guide starts a live Python stream on loopback. It serves Caliper JS assets and draws a heatmap and scalar curve in a browser. Complete [Installation](../introduction/installation.md) first so Python can import `caliper` and `numpy`.

```mermaid
flowchart LR
    py["Python Script"] -->|caliper.serve| srv["Loopback HTTP and WebSocket"]
    srv -->|index.html and caliper-view.js| browser["Web Browser"]
    srv -->|WebSocket /v3/stream| browser
    browser -->|Pause and Step| srv
```

## Browser Asset Verification

A wheel installation of Caliper Py ships the compiled TypeScript bundles and the WebAssembly views under `python/caliper/_web/`. A source checkout stores the TypeScript bundles (`caliper-view.js`, `caliper-widget.js`, `caliper-controls-widget.js`, `index.html`, and `blueprint.html`) in Git. The WebAssembly views (`caliper-views-loader.js`, `caliper-views.js`, and `caliper-views.wasm`) are optional build outputs.

1. Run this command to verify the required browser assets in your environment:

```sh
python3 -c "from caliper import _assets; _assets.check_assets(); print(_assets.asset_dir()); print('missing wasm:', _assets.missing_views())"
```

2. If `missing_views()` lists absent files and you need WebGPU views, download the CI build:

```sh
python3 scripts/fetch_wasm.py
```

Without the WebAssembly files, `<caliper-view>` draws heatmaps, images, point clouds, series, and histograms with Canvas 2D. The Caliper Web instrument page requires the WebAssembly files and WebGPU. [WebGPU and Renderers](webgpu-and-renderers.md) explains the build and selection rules.

## Live Stream Startup

Create a script named `web_quickstart.py`. It starts a loopback server with `caliper.serve()` and registers one parameter. At each step, it publishes a heatmap and a loss curve.

```python
import math
import time
import numpy as np
import caliper

server = caliper.serve(port=0)
print("viewer:", server.url, flush=True)
print("stream:", server.stream_url, flush=True)

gain = caliper.param("gain", 1.0, min=0.1, max=4.0)

rng = np.random.default_rng(0)
grid = rng.standard_normal((32, 32)).astype(np.float32)

try:
    for step in range(200):
        caliper.step(step)
        scale = float(gain.value)
        caliper.show(grid * scale, "weights", cmap="rdbu")
        loss = math.exp(-step / 40.0) / scale
        caliper.series(loss, "loss")
        time.sleep(0.05)
finally:
    caliper.close()
```

Run the script from your terminal:

```sh
python3 web_quickstart.py
```

The script prints two loopback links:

```text
viewer: http://127.0.0.1:<port>/?token=<token>
stream: ws://127.0.0.1:<port>/v3/stream?token=<token>
```

The server listens on `127.0.0.1` only and creates a random session token for each run. Static files serve without the token, while the WebSocket stream requires the token in its URL query.

## Built-In Viewer Page

Open the printed `viewer` link in a browser on the same machine. The viewer page (`index.html`) reads the token from its URL and opens one shared WebSocket to `/v3/stream`. It then adds one `<caliper-view>` plate for each published view.

Because the script calls `caliper.step()` and registers `gain` with `caliper.param()`, the page also renders `<caliper-controls>` above the grid. Drag the `gain` slider to change the heatmap amplitude, or click Pause and Step to control the loop.

## Remote Linux Streams

On a remote Linux machine with CUDA or NVIDIA GB10, `caliper.serve()` and `caliper serve` still bind to `127.0.0.1`. Open an SSH port tunnel from your workstation to map that remote port onto local loopback. Replace `<port>`, `<user>`, and `<host>` with the printed server port and your remote SSH login:

```sh
ssh -L <port>:127.0.0.1:<port> <user>@<host>
```

Keep the SSH terminal open and paste the printed `http://127.0.0.1:<port>/?token=<token>` link into your local browser. Caliper Web loads the viewer page and connects over `127.0.0.1` while SSH encrypts traffic to the remote machine. Because the browser sees `127.0.0.1`, loopback `Host` checks, `Origin` checks, and WebGPU stay active with no firewall changes.

## Custom Page Check

You can place the same live views inside your own HTML page. Save the file below as `custom.html` and replace `<port>` and `<token>` with values from your script output:

```html
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Custom Caliper Page</title>
  <script type="module" src="http://127.0.0.1:<port>/caliper-view.js"></script>
</head>
<body>
  <caliper-controls src="ws://127.0.0.1:<port>/v3/stream?token=<token>"></caliper-controls>
  <caliper-view src="ws://127.0.0.1:<port>/v3/stream?token=<token>" view="weights" height="320"></caliper-view>
  <caliper-view src="ws://127.0.0.1:<port>/v3/stream?token=<token>" view="loss" height="240"></caliper-view>
</body>
</html>
```

Serve `custom.html` from a local HTTP server on `127.0.0.1`, such as `python3 -m http.server 8000 --bind 127.0.0.1`. Then open `http://127.0.0.1:8000/custom.html`. Do not open `custom.html` over `file://`, because browsers enable WebGPU only on `https://` or loopback `http://`.

All three elements share the same `src` URL, so Caliper JS opens one WebSocket connection for the page.

## Next Steps

- Read [Live View Pages](live-page-embed.md) for DOM events, linked selection, data-view pickers, and CORS rules.
- Read [Recording Replay](recording-replay.md) to embed static `.calrec` recordings with `<caliper-replay>`.
- Read [Hub Streams](hub-streaming.md) to stream several scripts through one persistent `caliper serve` process.
- Read [Caliper JS Elements](browser-elements.md) for the complete attribute, method, and event reference.
