---
kind: procedure
---

# Live View Pages

A custom HTML page can display live views and session controls directly from `caliper.serve()` or `caliper serve` with `<caliper-view>` and `<caliper-controls>`. Every element reads [Caliper Wire Protocol](../reference/wire-protocol.md) over loopback WebSocket. Elements with the same `src` on one page share one socket.

## Script Import and Elements

Load `caliper-view.js` as an ES module from the stream server or from your own static asset folder. That module registers `<caliper-view>` and `<caliper-controls>` automatically.

```html
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Live Training Dashboard</title>
  <script type="module" src="http://127.0.0.1:7340/caliper-view.js"></script>
  <style>
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 12px; }
  </style>
</head>
<body>
  <caliper-controls src="ws://127.0.0.1:7340/v3/stream?token=TOKEN"></caliper-controls>
  <div class="grid">
    <caliper-view src="ws://127.0.0.1:7340/v3/stream?token=TOKEN" view="embedding" link details run-controls></caliper-view>
    <caliper-view src="ws://127.0.0.1:7340/v3/stream?token=TOKEN" view="conv1.act" height="360" link></caliper-view>
    <caliper-view src="ws://127.0.0.1:7340/v3/stream?token=TOKEN" view="loss,val_loss" kind="series" height="260"></caliper-view>
  </div>
</body>
</html>
```

Pass a comma-separated list to `view` to draw multiple series on one plate (that plate draws with Canvas 2D). When the stream comes from a hub with multiple sessions, append `&session=<id>` to `src` to attach to one session.

Set the element height through the `height` attribute in CSS pixels (default `320`, header included). You can also set the `--caliper-view-height` CSS custom property.

## Shared Stream Client

When JavaScript code creates elements dynamically, import `connect(src)` from `caliper-view.js`. Then assign the returned client to each element's `source` property:

```js
import { connect } from 'http://127.0.0.1:7340/caliper-view.js';

const client = connect('ws://127.0.0.1:7340/v3/stream?token=TOKEN');
client.listen({
  onViews(views) {
    console.log('views:', views.map((v) => v.name));
  },
  onStatus(state) {
    console.log('status:', state);
  },
});
client.connect();

const plate = document.createElement('caliper-view');
plate.setAttribute('view', 'weights');
plate.source = client;
document.body.append(plate);
```

When an element receives a custom non-replay `source` property instead of a `src` attribute, it draws with Canvas 2D. To let `<caliper-view>` use the WebAssembly views on WebGPU, set the `src` attribute to the `ws://` URL directly.

## Linked Selection and Events

Add `link` to share item selections across views that share an item space ([Linked Selection Messages](../reference/linked-selection-messages.md#linked-selection)). Add `details` beside `link` to render producer item fields below the view where the selection occurred.

Add `run-controls` to show Pause or Resume and Step buttons directly inside the `<caliper-view>` header. Listen for DOM events on any view or controls element to connect page logic:

```js
const view = document.querySelector('caliper-view[view="embedding"]');
const controls = document.querySelector('caliper-controls');

view.addEventListener('caliper-select', (e) => {
  console.log('local selection:', e.detail);
});

view.addEventListener('caliper-selection', (e) => {
  console.log('linked selection:', e.detail.space, e.detail.items);
});

view.addEventListener('caliper-dataview', (e) => {
  console.log('picked data view:', e.detail);
});

controls.addEventListener('caliper-controls-change', (e) => {
  console.log('controls state:', e.detail);
});
```

Call `view.pause()`, `view.resume()`, `view.step(1)`, `controls.setParam(name, value)`, or `controls.runAction(name)` from JavaScript to drive a controllable session. Each method resolves with the producer's `CONTROL_REPLY` message, or `null` when the server refuses control.

## Data View Selection and Renderer Overrides

Read `view.dataView` to inspect the active data view, or assign a new object to send a `VIEW_REQUEST` to the producer:

```js
view.dataView = { index: { layer: 2 } };
```

Read `view.renderer` to check whether a plate draws with `'wasm'` or `'canvas2d'`. Set `renderer="ts"` on an element to force Canvas 2D. Set `wasm-base="/path/to/wasm/"` to load the three WebAssembly files from another folder.

If the WebSocket drops, `<caliper-view>` retries with backoff from 0.5 seconds up to 30 seconds. A drawn view keeps its last canvas visible. Call `view.retry()` to cancel the backoff timer and reconnect at once.

## Asset Hosting and CORS

Both `caliper.serve()` and `caliper serve --assets <dir>` serve static files from `python/caliper/_web/` without a token. Those files hold code and no run data. Every HTTP request must pass the loopback `Host` check (`127.0.0.1:<port>` or `localhost:<port>`).

A page on another loopback origin (such as `http://127.0.0.1:8000` or JupyterLab) can import `caliper-view.js` or `caliper-views-loader.js`. The server echoes that accepted `Origin` in `Access-Control-Allow-Origin` with `Vary: Origin`. On your own static server, serve `.wasm` as `application/wasm` and `.js` as `text/javascript; charset=utf-8` with the same CORS header. See [Caliper Wire Protocol](../reference/wire-protocol.md#upgrade-request) for the full origin allow-list.
