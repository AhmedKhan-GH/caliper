// caliper-views-loader.js: mounts Caliper's own views (the WebAssembly view
// layer of web/wasm) on a page. One ES module with no imports of its own; it
// fetches the module's two files from `assetBase`:
//
//   import { mountCaliperViews } from '<assetBase>caliper-views-loader.js';
//   const handle = await mountCaliperViews(container, {
//     src,          // 'ws://127.0.0.1:<port>/v3/stream?token=<token>'
//     view,         // the view to show; '' or absent: every view of the session
//     kind,         // 'heatmap' | 'image' | 'points' | 'series' | 'histogram' | 'scene' | 'ui', optional
//     height,       // CSS pixels, optional (default: fill the container)
//     header,       // false: the page shows the view's name itself, so the view has no title bar
//     assetBase,    // where caliper-views.js and .wasm are; default: beside this file
//     onSelect,     // (detail, view) => {}, every selection; {} clears it
//     onEvent,      // ({ view, type, detail }) => {}, every select, pick and hover
//     onInfo,       // (facts, view) => {}, what a header says about the view, as it changes
//     onToggle,     // (name, on, view) => {}, a view changed a header toggle itself ('follow')
//     augment,      // (detail, view) => detail, adds to a selection's detail before it is sent (3.1 item space)
//     onDataView,   // (dataView) => {}, every data view the producer resolved
//     compat,       // true: a WebGPU device in compatibility mode; default globalThis.caliperViewsCompat
//                   // pieces, for a comparison; default globalThis.caliperViewsShapes, else 'pieces'
//     feed,         // 'page': scene programs; 'ui': Luau UI piece; 'frames': wire v3 frames from the page (no WebSocket);
//                   // 'session': the app's own runtime draws the instrument page from page.snapshot answers
//     instrument,   // feed 'session': the saved instrument of the page's address; '' for the one open in the app
//     onStopped,    // feed 'session': (message) => {}, the module's frame stopped with an error
//     onFrame,      // feed 'frames': (bytes, handle) => {}, outgoing wire v3 frames from the viewer
//     onUiState,    // feed 'ui': (id, value, panel) => {}, local state writes emitted by a UI piece
//     onUiPick,     // feed 'ui': (pick, panel) => {}, local pick updates (object or null to clear) emitted by a UI piece
//     onUiCursor,   // feed 'ui': (cursor, panel) => {}, local cursor updates emitted by a UI piece
//     onUiAudio,    // feed 'ui' or 'session': (panel, actionsJson) => {}, audio playback actions emitted by a UI piece
//     audio,        // true: enable browser WebAudio and Luau audio.* global (off by default)
//     scene,        // feed 'page': the scene view's {space, up, units, labels, scale_bar, view_camera, views}
//     assetQuery,   // a query such as '?token=<token>' for the module's two files, when their server needs one
//   });
//   handle.setDataView({ index: { layer: 2 } });   // a VIEW_REQUEST
//   handle.setToggle('follow', false);             // a header toggle of the view
//   handle.resetView();                            // the view as it opened: its fit, no selection
//   handle.setLink('points', [3, 9]);              // a linked selection to draw (3.1)
//   handle.destroy();
//
// With feed 'page', handle.feedProgram(json) hands the module one PROGRAM of
// an instance of a piece ({op, id, piece, manifest, bind, params, panel,
// segments, common, derive, draw}) and handle.feedResource(r, bytes) one
// version of a published resource ({program, resource, step, count, stride,
// width, height} and its Uint8Array); the module checks both as it checks a
// relay of the stream. handle.select(picks) gives its programs the linked
// selection of the page's picks, and handle.setStarting({view_camera, views})
// the panel's starting camera when the blueprint changes it.
//
// A selection, pick or hover goes to the producer as an EVENT on the mount's
// own connection, with the same detail the <caliper-view> element's
// TypeScript views send (wire protocol v3, "Events"), and to these callbacks.
//
// Each mount is its own module instance with its own canvas, WebGPU device,
// heap and WebSocket; the compiled WebAssembly module is shared by every mount
// on the page, so the second mount does not fetch or compile again. Every
// listener sits on the mount's own canvas, which is created inside `container`
// (never looked up in the document), so a container inside a shadow root works.

// The live view kinds these views draw. A page draws the other kinds itself
// (the <caliper-view> element uses its TypeScript views for them). A scene
// (the protocol 3.2 draft) is drawn by these views only.
export const CALIPER_VIEWS_KINDS = Object.freeze(['heatmap', 'image', 'points', 'series', 'histogram', 'scene']);

const compiled = new Map();   // assetBase -> Promise<{ factory, wasm }>

function base(assetBase) {
  if (assetBase) return new URL(assetBase, location.href).href.replace(/\/?$/, '/');
  return new URL('.', import.meta.url).href;
}

async function compileWasm(url) {
  const response = fetch(url, { mode: 'cors', credentials: 'omit' });
  if (WebAssembly.compileStreaming) {
    try {
      return await WebAssembly.compileStreaming(response);
    } catch (e) {
      // A server without the application/wasm type: compile from the bytes.
    }
  }
  const r = await fetch(url, { mode: 'cors', credentials: 'omit' });
  if (!r.ok) throw new Error(`caliper-views: ${url}: HTTP ${r.status}`);
  return WebAssembly.compile(await r.arrayBuffer());
}

// Fetches and compiles the module once per assetBase. Optional: a mount does
// it anyway, but a page may start it early.
export function preloadCaliperViews(assetBase, assetQuery = '') {
  const b = base(assetBase);
  if (!compiled.has(b)) {
    const p = Promise.all([import(b + 'caliper-views.js' + assetQuery), compileWasm(b + 'caliper-views.wasm' + assetQuery)])
      .then(([mod, wasm]) => ({ factory: mod.default, wasm }));
    p.catch(() => compiled.delete(b));   // a failed load may be retried
    compiled.set(b, p);
  }
  return compiled.get(b);
}

export async function mountCaliperViews(container, options = {}) {
  const { src = '', view = '', kind = '', height, header = true, assetBase, onSelect, onEvent, onInfo, onToggle, augment, onDataView,
          onFrame, onUiState, onUiPick, onUiCursor, onUiAudio, audio = false, compat = globalThis.caliperViewsCompat ?? false, feed = '', scene, assetQuery = '',
          instrument = '', onStopped, onPageDraw } = options;
  if (!container) throw new Error('caliper-views: no container element');
  if (!navigator.gpu) throw webGpuUnavailable('caliper-views: this browser has no WebGPU');

  const { factory, wasm } = await preloadCaliperViews(assetBase, assetQuery);
  const canvas = document.createElement('canvas');
  canvas.tabIndex = 0;
  canvas.style.display = 'block';
  canvas.style.width = '100%';
  canvas.style.height = height ? `${height}px` : '100%';
  container.appendChild(canvas);

  let ready, failReady;
  const readyPromise = new Promise((resolve, reject) => { ready = resolve; failReady = reject; });
  // Device initialization can fail before the caller receives the handle.
  void readyPromise.catch(() => {});
  let handle = null;
  let destroyed = false;
  let readiness = 'pending';
  let stoppedMessage;
  let module;
  const scriptUrl = base(assetBase) + 'caliper-views.js' + assetQuery;
  const recordStoppedMessage = () => {
    if (module && stoppedMessage !== undefined) (module.caliperStats ??= {}).error = stoppedMessage;
  };
  const stopDrawing = (message) => {
    if (destroyed || readiness === 'failed') return false;
    const pending = readiness === 'pending';
    readiness = 'failed';
    stoppedMessage = message;
    recordStoppedMessage();
    console.error('[caliper-views]', message);
    // Let the module return from its graphics callback before the page tears it down.
    queueMicrotask(() => {
      if (destroyed) return;
      recordStoppedMessage();
      onStopped?.(message);
    });
    if (pending) failReady(new Error(message));
    return true;
  };
  const onModuleError = (event) => {
    const stack = event.error?.stack;
    if (!module || typeof stack !== 'string' || !stack.includes(scriptUrl + ':')) return;
    if (stopDrawing(event.error.message || event.message)) event.preventDefault();
  };
  const onPageFailure = (message, unavailable) => {
    if (destroyed || readiness === 'failed') return;
    if (readiness === 'ready') {
      stopDrawing(message);
    } else {
      readiness = 'failed';
      failReady(unavailable ? webGpuUnavailable(message) : new Error(message));
    }
  };
  if (feed === 'session') window.addEventListener('error', onModuleError);
  const queuedFrames = [];
  const emitFrame = (bytes) => {
    if (!onFrame || destroyed) return;
    if (!handle) {
      queuedFrames.push(bytes);
      return;
    }
    queueMicrotask(() => { if (!destroyed) onFrame(bytes, handle); });
  };
  const emitUiState = (panel, id, valueJson) => {
    if (!onUiState || destroyed) return;
    if (view && panel !== view) return;
    let parsed = null;
    try {
      parsed = JSON.parse(valueJson);
    } catch {
      parsed = valueJson;
    }
    onUiState(id, parsed, panel);
  };
  const emitUiPick = (panel, pickJson) => {
    if (!onUiPick || destroyed) return;
    if (view && panel !== view) return;
    let parsed = null;
    try {
      parsed = JSON.parse(pickJson);
    } catch {
      parsed = null;
    }
    onUiPick(parsed, panel);
  };
  const emitUiCursor = (panel, cursorJson) => {
    if (!onUiCursor || destroyed) return;
    if (view && panel !== view) return;
    let parsed = null;
    try {
      parsed = JSON.parse(cursorJson);
    } catch {
      parsed = null;
    }
    if (parsed && typeof parsed === 'object') onUiCursor(parsed, panel);
  };
  const emitUiAudio = (panel, actionsJson) => {
    if (!onUiAudio || destroyed) return;
    if (view && panel !== view) return;
    onUiAudio(panel, actionsJson);
  };
  const caliperConfig = { src, view, kind, header: header ? 'true' : 'false', compat: compat ? 'true' : 'false',
                          feed, scene: scene ? JSON.stringify(scene) : '', instrument };
  if (audio === true) caliperConfig['audio'] = true;
  try {
    let failInstantiation;
    const instantiationFailure = new Promise((_, reject) => { failInstantiation = reject; });
    module = await Promise.race([factory({
      canvas,
      caliperConfig,
      instantiateWasm: (imports, receive) => {
        WebAssembly.instantiate(wasm, imports).then((instance) => receive(instance, wasm)).catch(failInstantiation);
        return {};
      },
      onReady: () => {
        if (destroyed || readiness !== 'pending') return;
        readiness = 'ready';
        ready();
      },
      onPageFailure,
      onPageDraw: (covered) => {
        if (!destroyed && readiness !== 'failed') onPageDraw?.(covered);
      },
      onDataView: (v, dataView) => { if (onDataView && (!view || v === view)) onDataView(dataView, v); },
      onEvent: (v, type, detail) => {
        if (onEvent) onEvent({ view: v, type, detail });
        if (type === 'select' && onSelect) onSelect(detail, v);
      },
      onInfo: (v, facts) => { if (onInfo && (!view || v === view)) onInfo(facts, v); },
      onToggle: (v, name, on) => { if (onToggle && (!view || v === view)) onToggle(name, on, v); },
      onAugment: (v, detail) => (augment ? augment(detail, v) : null),
      onFrame: emitFrame,
      ['onUiState']: emitUiState,
      ['onUiPick']: emitUiPick,
      ['onUiCursor']: emitUiCursor,
      ['onUiAudio']: emitUiAudio,
      print: () => {},
      printErr: (t) => console.warn('[caliper-views]', t),
    }), instantiationFailure]);
    module['onUiState'] = emitUiState;
    module['onUiPick'] = emitUiPick;
    module['onUiCursor'] = emitUiCursor;
    module['onUiAudio'] = emitUiAudio;
    recordStoppedMessage();
  } catch (e) {
    if (feed === 'session') window.removeEventListener('error', onModuleError);
    canvas.remove();
    throw e;
  }

  handle = {
    canvas,
    module,
    // Resolves once the first snapshot has been drawn.
    ready: readyPromise,
    // The module's counters (frames, updates, bytes, heap, the connection state).
    get stats() { return { ...(module.caliperStats || {}) }; },
    // Asks the producer for another data view of the shown view (VIEW_REQUEST);
    // onDataView hears the one it resolves. False when it could not be sent.
    setDataView(dataView) {
      if (destroyed) return false;
      const p = module.stringToNewUTF8(JSON.stringify(dataView ?? {}));
      const ok = module._caliper_views_set_data_view(p) === 1;
      module._free(p);
      return ok;
    },
    // Sets a header toggle of the view: 'follow' (series: the axes fit the
    // data each frame) or 'log' (series and histogram: y on a log scale).
    setToggle(name, on) {
      if (destroyed) return false;
      const p = module.stringToNewUTF8(String(name));
      const ok = module._caliper_views_set_toggle(p, on ? 1 : 0) === 1;
      module._free(p);
      return ok;
    },
    // Returns the view to its state as it opened: a points camera fitted to the
    // data's box, an image fitted to its area, a plot's axes following the data
    // on a linear scale, no selection. The double clicks and F do it in parts.
    resetView() {
      if (destroyed) return false;
      return module._caliper_views_reset_view() === 1;
    },
    // Draws a linked selection (3.1): the axis of the view that carries the
    // selection's item space ('points', 'rows', 'columns' or 'steps', or '' to
    // clear) and the selected item ids.
    setLink(axis, items) {
      if (destroyed) return false;
      const a = module.stringToNewUTF8(String(axis || ''));
      const j = module.stringToNewUTF8(JSON.stringify(Array.from(items || [])));
      const ok = module._caliper_views_set_link(a, j) === 1;
      module._free(a);
      module._free(j);
      return ok;
    },
    // feed 'page' or 'ui': one PROGRAM of an instance of a piece, as an object. True
    // when the module took it to check; a refusal shows in stats.programs.
    feedProgram(program) {
      if (destroyed || (feed !== 'page' && feed !== 'ui' && kind !== 'ui')) return false;
      const p = module.stringToNewUTF8(JSON.stringify(program));
      const ok = module._caliper_views_feed_program(p) === 1;
      module._free(p);
      return ok;
    },
    // feed 'page' or 'ui': one version of a published resource and its bytes (a
    // Uint8Array of count * stride bytes).
    feedResource(r, bytes) {
      if (destroyed || (feed !== 'page' && feed !== 'ui' && kind !== 'ui') || !(bytes instanceof Uint8Array)) return false;
      const uint32 = (n) => Number.isInteger(n) && n >= 0 && n <= 0xffffffff;
      if (!uint32(r.count) || !uint32(r.stride) || !uint32(r.width || 0) || !uint32(r.height || 0) ||
          !Number.isSafeInteger(r.step) || r.step < 0 || r.count * r.stride !== bytes.length ||
          (r.elements != null && !uint32(r.elements))) return false;
      const prog = module.stringToNewUTF8(String(r.program));
      const res = module.stringToNewUTF8(String(r.resource));
      const format = module.stringToNewUTF8(r.format || '');
      const at = bytes.length ? module._malloc(bytes.length) : 0;
      if (bytes.length && !at) {
        module._free(prog);
        module._free(res);
        module._free(format);
        return false;
      }
      if (bytes.length) module.HEAPU8.set(bytes, at);
      const ok = module._caliper_views_feed_resource(prog, res, Number(r.step) || 0, r.count >>> 0, r.stride >>> 0,
        (r.width || 0) >>> 0, (r.height || 0) >>> 0, at, bytes.length >>> 0, format, r.elements ?? -1) === 1;
      if (at) module._free(at);
      module._free(prog);
      module._free(res);
      module._free(format);
      return ok;
    },
    // feed 'page' or 'ui': the linked selection that every program reads, from the
    // page's picks: [{program, item, index, newest}].
    select(picks) {
      if (destroyed || (feed !== 'page' && feed !== 'ui' && kind !== 'ui')) return false;
      const p = module.stringToNewUTF8(JSON.stringify(Array.from(picks || [])));
      const ok = module._caliper_views_select(p) === 1;
      module._free(p);
      return ok;
    },
    // feed 'page': the panel's starting camera changed in the blueprint,
    // {view_camera, views} as the panel's options give them.
    setStarting(scene) {
      if (destroyed || feed !== 'page') return false;
      const p = module.stringToNewUTF8(JSON.stringify(scene || {}));
      const ok = module._caliper_views_set_starting(p) === 1;
      module._free(p);
      return ok;
    },
    // feed 'page' or 'ui': moves the page-local step cursor for scrubbing kept resource versions.
    setCursor(step, live) {
      if (destroyed || (feed !== 'page' && feed !== 'ui' && kind !== 'ui') ||
          typeof module._caliper_views_set_cursor !== 'function') return false;
      const n = Number(step);
      if (!Number.isFinite(n)) return false;
      return module._caliper_views_set_cursor(n, live ? 1 : 0) === 1;
    },
    // feed 'page' or 'ui': clears kept resource rings on run restart.
    clearResources() {
      if (destroyed || (feed !== 'page' && feed !== 'ui' && kind !== 'ui') ||
          typeof module._caliper_views_clear_resources !== 'function') return false;
      return module._caliper_views_clear_resources() === 1;
    },
    // feed 'session': the arguments of the page's next page.snapshot ({instrument, known_blueprint,
    // known_frame, cursor_step}), as JSON text, which the page posts as they are.
    snapshotRequest() {
      if (destroyed || feed !== 'session') return '{}';
      const at = module._caliper_views_page_request();
      try {
        return module.UTF8ToString(at);
      } finally {
        module._free(at);
      }
    },
    // feed 'session': one answer of page.snapshot, the command's whole envelope as the app sent it, as JSON
    // text, so that its 64-bit numbers reach the module as written. True when the page took it.
    applySnapshot(text) {
      if (destroyed || feed !== 'session' || typeof text !== 'string') return false;
      const ptr = module.stringToNewUTF8(text);
      try {
        return module._caliper_views_page_apply(ptr) === 1;
      } finally {
        module._free(ptr);
      }
    },
    // feed 'session': the small page summary, available as soon as a snapshot or local action applies.
    pageInfo() {
      if (destroyed || feed !== 'session') return null;
      return readPageJson(module, module._caliper_views_page_info());
    },
    // feed 'session': the last rendered frame's facts, without waiting for the next counters update.
    pageStats() {
      if (destroyed || feed !== 'session') return null;
      return readPageJson(module, module._caliper_views_page_stats());
    },
    // feed 'session': a layout action on this page. No command goes to the app.
    pageAction(action) {
      if (destroyed || feed !== 'session') return { ok: false };
      const ptr = module.stringToNewUTF8(JSON.stringify(action));
      try {
        return readPageJson(module, module._caliper_views_page_action(ptr)) ?? { ok: false };
      } finally {
        module._free(ptr);
      }
    },
    // Blocks local input, including a gesture that already holds pointer capture.
    setPageInputEnabled(enabled) {
      if (!destroyed && feed === 'session') module['caliperSetInputEnabled']?.(enabled);
    },
    setPageConnection(state) {
      if (destroyed || feed !== 'session') return;
      module._caliper_views_page_connection(state === 'connected' ? 1 : state === 'offline' ? 2 : 0);
    },
    // feed 'frames': one wire protocol v3 binary frame (Uint8Array) from the page.
    feedFrame(bytes) {
      if (destroyed || feed !== 'frames' || !(bytes instanceof Uint8Array) || !bytes.length) return false;
      const at = module._malloc(bytes.length);
      if (!at) return false;
      module.HEAPU8.set(bytes, at);
      const ok = module._caliper_views_feed_frame(at, bytes.length) === 1;
      module._free(at);
      return ok;
    },
    // feed 'ui': one UI piece payload ({id, piece, state, error, frame_ms, params, source}) or null.
    feedUiPiece(pieceObj) {
      if (destroyed || (feed !== 'ui' && kind !== 'ui')) return false;
      const ptr = module.stringToNewUTF8(JSON.stringify(pieceObj ?? null));
      try {
        return module._caliper_views_feed_ui_piece(ptr) === 1;
      } finally {
        module._free(ptr);
      }
    },
    // feed 'ui': bound panel series, tensors, tables, resources, selections, and active step.
    feedUiData(dataObj) {
      if (destroyed || (feed !== 'ui' && kind !== 'ui')) return false;
      const ptr = module.stringToNewUTF8(JSON.stringify(dataObj ?? {}));
      try {
        return module._caliper_views_feed_ui_data(ptr) === 1;
      } finally {
        module._free(ptr);
      }
    },
    // feed 'ui': blueprint state values ({<state_id>: value, ...}).
    feedUiState(stateObj) {
      if (destroyed || (feed !== 'ui' && kind !== 'ui')) return false;
      const ptr = module.stringToNewUTF8(JSON.stringify(stateObj ?? {}));
      try {
        return module._caliper_views_feed_ui_state(ptr) === 1;
      } finally {
        module._free(ptr);
      }
    },
    // feed 'ui' or 'session': browser WebAudio playback state snapshot JSON ({enabled, playing, position_s, active_source, clips}).
    feedUiAudio(infoOrJson) {
      if (destroyed || (feed !== 'session' && feed !== 'ui' && kind !== 'ui') ||
          typeof module._caliper_views_feed_ui_audio !== 'function') return false;
      const text = typeof infoOrJson === 'string' ? infoOrJson : JSON.stringify(infoOrJson ?? {});
      const ptr = module.stringToNewUTF8(text);
      try {
        return module._caliper_views_feed_ui_audio(ptr) === 1;
      } finally {
        module._free(ptr);
      }
    },
    // Says goodbye to the producer, releases the GPU and removes the canvas.
    destroy() {
      if (destroyed) return;
      destroyed = true;
      if (feed === 'session') {
        window.removeEventListener('error', onModuleError);
        failReady(new Error('caliper-views: the page closed'));
      }
      try {
        module._caliper_views_destroy();
      } catch (error) {
        // An aborted WebAssembly instance can refuse even its own teardown.
        if (readiness !== 'failed') throw error;
      } finally {
        canvas.remove();
      }
    },
  };
  if (queuedFrames.length && onFrame) {
    const pending = queuedFrames.splice(0);
    queueMicrotask(() => {
      for (const frame of pending) {
        if (destroyed) break;
        onFrame(frame, handle);
      }
    });
  }
  return handle;
}

function readPageJson(module, ptr) {
  if (!ptr) return null;
  try {
    return JSON.parse(module.UTF8ToString(ptr));
  } finally {
    module._free(ptr);
  }
}

function webGpuUnavailable(message) {
  const error = new Error(message);
  error.name = 'CaliperViewsUnavailable';
  return error;
}
