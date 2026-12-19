// Browser verifier for viewer_driver.py. The app serves the instrument page in Chromium.
// In programs mode, verify the scene programs' draw state and compare the drawn panels with their backgrounds.
// In not-open mode, read the banner and the state of every panel.
// In session mode, sample a submitted canvas draw and follow the replacement
// on the same document. The driver sends the link and change on standard input.
import path from 'node:path';
import { writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { createInterface } from 'node:readline';
import { pathToFileURL } from 'node:url';

export function redactCredentials(text) {
  return text.replace(/([?&]token=)[^&#\s"'<>]+/gi, '$1[redacted]')
    .replace(/\bBearer\s+[\w-]+/gi, 'Bearer [redacted]');
}

// The WebGPU canvas keeps its texture only through the task that draws it.
// Copy the panel content after the module's frame callback in that task.
export function installPanelPixelProbe({ rectKey, tolerance, submittedDraws = false }) {
  const raf = window.requestAnimationFrame.bind(window);
  const probe = document.createElement('canvas');
  const context = probe.getContext('2d', { willReadFrequently: true });
  let sample;
  let lastFrame;
  let submittedCanvas;
  let readSubmission;

  if (submittedDraws && typeof GPUCanvasContext !== 'undefined') {
    // Follow the canvas attachment through the command buffer. The scene
    // programs can submit offscreen work even when the page draw skips.
    const textures = new WeakMap();
    const views = new WeakMap();
    const encoders = new WeakMap();
    const buffers = new WeakMap();
    const getTexture = GPUCanvasContext.prototype.getCurrentTexture;
    GPUCanvasContext.prototype.getCurrentTexture = function (...args) {
      const texture = getTexture.apply(this, args);
      textures.set(texture, this.canvas);
      return texture;
    };
    const createView = GPUTexture.prototype.createView;
    GPUTexture.prototype.createView = function (...args) {
      const view = createView.apply(this, args);
      if (textures.has(this)) views.set(view, textures.get(this));
      return view;
    };
    const begin = GPUCommandEncoder.prototype.beginRenderPass;
    GPUCommandEncoder.prototype.beginRenderPass = function (descriptor) {
      const pass = begin.call(this, descriptor);
      for (const attachment of descriptor.colorAttachments) {
        const canvas = views.get(attachment?.view);
        if (canvas) encoders.set(this, canvas);
      }
      return pass;
    };
    const finish = GPUCommandEncoder.prototype.finish;
    GPUCommandEncoder.prototype.finish = function (...args) {
      const buffer = finish.apply(this, args);
      if (encoders.has(this)) buffers.set(buffer, encoders.get(this));
      return buffer;
    };
    const submit = GPUQueue.prototype.submit;
    GPUQueue.prototype.submit = function (commands) {
      submit.call(this, commands);
      for (const command of commands) {
        const canvas = buffers.get(command);
        if (canvas) submittedCanvas = canvas;
      }
    };
  }

  window.requestAnimationFrame = (callback) => raf((t) => {
    submittedCanvas = undefined;
    callback(t);
    if (!sample && !(readSubmission && submittedCanvas)) return;
    const canvas = document.querySelector('#canvas');
    if (!canvas?.width || !canvas.height) return;
    const state = window.caliperBlueprint?.debugState();
    if (readSubmission && submittedCanvas === canvas && state?.page) readSubmission(canvas, state);
    const facts = state?.page;
    if (!sample || !facts || facts.frames === lastFrame) return;
    lastFrame = facts.frames;
    sample(canvas, facts.panels);
  });

  const nextFrames = (count, read) => new Promise((resolve) => {
    lastFrame = window.caliperBlueprint.debugState().page.frames;
    sample = (canvas, panels) => {
      const result = read(canvas, panels);
      if (count === undefined || --count === 0) {
        sample = null;
        resolve(result);
      }
    };
  });

  const measurePixels = (canvas, panels, ids, counts) => {
    const bounds = canvas.getBoundingClientRect();
    const sx = canvas.width / bounds.width;
    const sy = canvas.height / bounds.height;
    for (const id of ids) {
      const rect = panels?.[id]?.[rectKey];
      if (!rect) continue;
      const x = Math.max(0, Math.ceil(rect.x * sx));
      const y = Math.max(0, Math.ceil(rect.y * sy));
      const w = Math.min(canvas.width, Math.floor((rect.x + rect.w) * sx)) - x;
      const h = Math.min(canvas.height, Math.floor((rect.y + rect.h) * sy)) - y;
      if (w <= 0 || h <= 0) continue;
      probe.width = w;
      probe.height = h;
      context.drawImage(canvas, x, y, w, h, 0, 0, w, h);
      const data = context.getImageData(0, 0, w, h).data;
      // The top-left pixel gives the background color of the panel content.
      // Allow for RGBA8 quantization during drawImage color conversion.
      let pixels = 0;
      for (let i = 0; i < data.length; i += 4) {
        const delta = Math.max(Math.abs(data[i] - data[0]), Math.abs(data[i + 1] - data[1]),
          Math.abs(data[i + 2] - data[2]));
        if (delta > tolerance) pixels++;
      }
      counts[id] = Math.max(counts[id] ?? 0, pixels);
    }
    return counts;
  };

  const afterSubmittedDraw = (read) => new Promise((resolve, reject) => {
    if (!submittedDraws || typeof GPUCanvasContext === 'undefined') {
      reject(new Error('WebGPU canvas submission evidence is unavailable'));
      return;
    }
    readSubmission = (canvas, state) => {
      try {
        const result = read(canvas, state);
        if (result === undefined) return;
        readSubmission = null;
        resolve(result);
      } catch (error) {
        readSubmission = null;
        reject(error);
      }
    };
  });

  window.__panelPixels = {
    measure: (frames, ids) => {
      const counts = {};
      return nextFrames(frames, (canvas, panels) => measurePixels(canvas, panels, ids, counts));
    },
    afterDraw: (read) => nextFrames(undefined, read),
    afterSubmittedDraw,
    measureSubmitted: (ids, ready) => afterSubmittedDraw((canvas, state) => {
      if (ready(state)) return measurePixels(canvas, state.page.panels, ids, {});
    }),
  };
}

// Record the adapter that creates the page module's WebGPU device.
function installAdapterProbe() {
  if (!globalThis.GPUAdapter) return;
  const requestDevice = GPUAdapter.prototype.requestDevice;
  GPUAdapter.prototype.requestDevice = async function (...args) {
    const device = await requestDevice.apply(this, args);
    const { vendor, architecture, device: id, description, isFallbackAdapter } = this.info;
    window.__viewerAdapter = { vendor, architecture, device: id, description, isFallbackAdapter };
    return device;
  };
}

async function readLinuxAdapter(page, project) {
  const adapter = await page.evaluate(() => window.__viewerAdapter ?? null);
  const hardware = project === 'webgpu';
  const matches = hardware
    ? adapter?.vendor === 'nvidia' && adapter.isFallbackAdapter === false
    : adapter?.isFallbackAdapter === true && /swiftshader/i.test(adapter.architecture);
  if (!matches) {
    const expected = hardware ? 'a hardware NVIDIA adapter' : 'the SwiftShader adapter';
    throw new Error(`Expected ${expected}, got ${JSON.stringify(adapter)}`);
  }
  return adapter;
}

async function readPrograms(page, out, session, instrument) {
  const admitted = await page.waitForFunction(({ appSession, instrument }) => {
    const state = window.caliperBlueprint?.debugState();
    const programs = state?.page.programs ?? [];
    const active = state?.page.instrument === instrument && !state.page.covered &&
      document.querySelector('#drawing')?.inert === false;
    if (programs.length < 2 || !programs.every((p) =>
      (p.draw?.state === 'running' && (appSession ? active && p.draw.draws > 0 : p.frames >= 1)) ||
      p.draw?.state === 'stopped' || p.draw?.state === 'refused' || p.state === 'refused')) return false;
    return { run: state.page.run, workspaceGeneration: state.page.workspaceGeneration };
  }, { appSession: session, instrument }, { timeout: 0 });
  const scope = await admitted.jsonValue();
  await admitted.dispose();
  out.programs = await page.evaluate(() => window.caliperBlueprint.debugState().page.programs.map((p) => ({
    id: p.id, panel: p.panel, state: p.state, module: p.draw?.state, code: p.code, frames: p.frames,
  })));
  // A stopped or refused renderer supplies a terminal result without another draw.
  if (!out.programs.every((p) => p.module === 'running')) return;
  if (session) {
    out.counts = await page.evaluate(({ instrument, scope }) =>
      window.__panelPixels.measureSubmitted(['digits', 'matrix'], (state) => {
        const drawing = document.querySelector('#drawing');
        if (state.status !== 'connected' || state.answer !== 'ok' || !state.openInApp || state.disconnected ||
            state.replacing || state.page.covered || drawing?.inert !== false ||
            drawing.classList.contains('quiet')) return false;
        if (state.page.instrument !== instrument || state.page.run !== scope.run ||
            state.page.workspaceGeneration !== scope.workspaceGeneration) {
          throw new Error('The session changed instruments, runs, or workspaces before the program pixel sample');
        }
        const programs = state.page.programs;
        const stopped = programs.find((p) =>
          p.draw?.state === 'stopped' || p.draw?.state === 'refused' || p.state === 'refused');
        if (stopped) throw new Error(`The program ${stopped.id} stopped or was refused: ${stopped.code}`);
        return programs.length >= 2 && programs.every((p) => p.draw?.state === 'running' && p.draw.draws > 0);
      }), { instrument, scope });
  } else {
    out.counts = await page.evaluate(() => window.__panelPixels.measure(undefined, ['digits', 'matrix']));
  }
}

async function readNotOpen(page, out) {
  await page.waitForFunction(() => {
    const s = window.caliperBlueprint?.debugState();
    const panels = Object.values(s?.page.panels ?? {});
    return s?.notOpen && panels.length > 0 && panels.every((p) => p.state != null);
  }, null, { timeout: 0 });
  const s = await page.evaluate(() => window.caliperBlueprint.debugState());
  if (Object.values(s.page.panels).some((p) => p.sceneRect != null) ||
      s.page.programs.some((p) => p.draw?.state === 'running')) {
    throw new Error('An offline dashboard still holds live scene output');
  }
  out.banner = s.banner;
  out.panels = Object.entries(s.page.panels).map(([id, p]) => ({ id, state: p.state }));
}

function watchSession(page) {
  const exchangeStatus = [];
  const writeCommands = new Set();
  let snapshots = 0;
  let navigations = 0;
  page.on('load', () => { navigations++; });
  page.on('request', (request) => {
    const path = new URL(request.url()).pathname;
    if (request.method() !== 'POST' || !path.startsWith('/v0/commands/')) return;
    const command = path.slice('/v0/commands/'.length);
    if (command !== 'page.snapshot') writeCommands.add(command);
  });
  page.on('response', (response) => {
    const request = response.request();
    if (request.method() !== 'POST') return;
    const path = new URL(response.url()).pathname;
    if (path === '/v0/session') exchangeStatus.push(response.status());
    if (path === '/v0/commands/page.snapshot' && response.status() === 200 &&
        request.headers()['x-caliper-origin'] === 'ui') snapshots++;
  });
  return async (instrument, openInApp) => {
    const facts = await page.evaluate(() => {
      const s = window.caliperBlueprint.debugState();
      return {
        linkRemoved: !new URLSearchParams(location.search).has('token'),
        connected: s.status === 'connected' && s.answer === 'ok',
        instrument: s.instrument,
        openInApp: s.openInApp,
      };
    });
    if (exchangeStatus.length !== 1 || exchangeStatus[0] !== 200 || !facts.linkRemoved || !snapshots) {
      throw new Error('Open in Browser did not exchange the launch code for a live browser session');
    }
    if (!facts.connected || facts.instrument !== instrument || facts.openInApp !== openInApp) {
      throw new Error('The browser session did not stay connected to the requested instrument');
    }
    if (navigations !== 1) throw new Error('The browser session changed documents');
    if (writeCommands.size) throw new Error('The read-only browser session sent another command');
    return { ...facts, navigations, exchangeStatus: exchangeStatus[0], snapshots };
  };
}

function installDisplayTrace() {
  const trace = { rows: [], recording: false, last: '', coverImage: null, document };
  window.caliperDisplayTrace = trace;
  const raf = window.requestAnimationFrame.bind(window);
  window.requestAnimationFrame = (callback) => raf((time) => {
    callback(time);
    const state = window.caliperBlueprint?.debugState();
    const drawing = document.querySelector('#drawing');
    const shown = drawing && !drawing.classList.contains('quiet');
    if (!state?.page || !shown) return;
    if (!trace.recording) return;
    const row = {
      run: state.page.run, instrument: state.page.instrument, covered: state.page.covered,
      inert: drawing.inert, answer: state.answer, connection: state.status,
    };
    const key = JSON.stringify(row);
    if (key === trace.last) return;
    trace.last = key;
    trace.rows.push(row);
    if (row.covered && row.inert && !trace.coverImage) {
      // Sample in the draw callback, before WebGPU releases the canvas texture.
      const canvas = document.querySelector('#canvas');
      if (canvas?.width && canvas.height) trace.coverImage = canvas.toDataURL('image/png');
    }
  });
}

async function beginDisplayTrace(page) {
  return page.evaluateHandle(() => {
    const trace = window.caliperDisplayTrace;
    trace.recording = true;
    return trace.document;
  });
}

async function checkDisplayTransition(page, sameDocument, from, to, key) {
  const handle = await page.waitForFunction(({ from, to, key }) => {
    const trace = window.caliperDisplayTrace;
    if (!trace.recording) throw new Error('The browser replaced the traced document');
    const rows = trace.rows;
    const ready = (row) => !row.inert && !row.covered && row.answer === 'ok' &&
      row.connection === 'connected';
    const first = rows.findIndex((row) => row[key] === to && ready(row));
    if (first < 0) return false;
    const cover = rows.findIndex((row) => row.inert && row.covered);
    const relevant = rows.slice(cover, first);
    return { rows: rows.slice(0, first + 1), cover, first,
      valid: from !== to && cover >= 0 && cover < first &&
        rows.slice(0, cover).every((row) => !ready(row) || row[key] === from) &&
        relevant.every((row) => row.inert && row.covered) };
  }, { from, to, key }, { timeout: 0 });
  const transition = await handle.jsonValue();
  await handle.dispose();
  if (!transition.valid) throw new Error('The page did not keep the cover through the first replacement draw');
  if (!await page.evaluate((original) => original === document, sameDocument))
    throw new Error('The replacement drew in another document');
  return transition;
}

function installRunAgainTrace({ instrument, original }) {
  const drawing = document.querySelector('#drawing');
  const rows = [];
  const resolve = {};
  const trace = { rows, baseline: null, released: false, earlyInput: false, images: {}, beforeEvidence: {} };
  for (const name of ['before', 'first', 'replacement', 'finished']) {
    trace[name] = new Promise((done) => { resolve[name] = done; });
  }
  window.caliperRunAgainTrace = trace;
  new MutationObserver(() => {
    if (trace.baseline !== null && !trace.released && !drawing.inert &&
        window.caliperBlueprint.debugState().page.snapshots > trace.baseline) trace.earlyInput = true;
  }).observe(drawing, { attributes: true, attributeFilter: ['inert'] });
  const capture = (canvas, regions, saveImage = true) => {
    const copy = document.createElement('canvas');
    copy.width = canvas.width;
    copy.height = canvas.height;
    const context = copy.getContext('2d', { willReadFrequently: true });
    context.drawImage(canvas, 0, 0);
    const bounds = canvas.getBoundingClientRect();
    const sx = canvas.width / bounds.width;
    const sy = canvas.height / bounds.height;
    for (const rect of regions) {
      const x = Math.max(0, Math.ceil(rect.x * sx));
      const y = Math.max(0, Math.ceil(rect.y * sy));
      const w = Math.min(canvas.width, Math.floor((rect.x + rect.w) * sx)) - x;
      const h = Math.min(canvas.height, Math.floor((rect.y + rect.h) * sy)) - y;
      if (w <= 0 || h <= 0) throw new Error('The submitted canvas region is absent');
      const data = context.getImageData(x, y, w, h).data;
      let color;
      let visible = false;
      for (let i = 0; i < data.length; i += 4) {
        if (!data[i + 3]) continue;
        const rgb = (data[i] << 16) | (data[i + 1] << 8) | data[i + 2];
        color ??= rgb;
        if (rgb !== color) { visible = true; break; }
      }
      if (!visible) throw new Error('The submitted canvas region has no visible image content');
    }
    if (saveImage) return copy.toDataURL('image/png');
  };
  window.__panelPixels.afterSubmittedDraw((canvas, s) => {
    const { page } = s;
    const bounds = canvas.getBoundingClientRect();
    const panels = {};
    const pieces = {};
    for (const id of ['class_projection', 'digit_inspector']) {
      const rect = page.panels?.[id]?.contentRect;
      const piece = page.uiPieces?.[id];
      const region = rect?.w > 0 && rect?.h > 0;
      const terminal = !!(piece?.errorCard || piece?.stopped || piece?.emptyState || piece?.partialFrame || piece?.code);
      pieces[id] = { region, output: !!piece, terminal, loading: !!piece?.loading, running: !!piece?.running,
        published: !!piece?.published, retained: !!piece?.keptLastGoodFrame, held: !!piece?.heldMark };
      if (region && (piece?.published || piece?.keptLastGoodFrame) && !piece.errorCard && !piece.heldMark)
        panels[id] = { ...rect, x: bounds.x + rect.x, y: bounds.y + rect.y };
    }
    const row = {
      run: page.run, instrument: page.instrument, generation: page.workspaceGeneration,
      frame: page.frameVersion, snapshot: page.snapshots, load: page.loadState,
      inert: drawing.inert, covered: page.covered, answer: s.answer, connection: s.status, panels,
      visible: !drawing.classList.contains('quiet') && document.querySelector('#notice')?.hidden === true,
      disconnected: s.disconnected,
    };
    const panelRegions = () => Object.values(panels).map((rect) =>
      ({ ...rect, x: rect.x - bounds.x, y: rect.y - bounds.y }));
    if (trace.baseline === null) {
      if (trace.beforeEvidence.accepted || row.run !== original || row.load !== 'finished' ||
          !row.visible || row.inert || row.covered) return;
      // A finished run and an uncovered canvas can precede a panel's first
      // publication. Only an explicit UI wait can defer this submitted draw.
      const evidence = {
        snapshot: row.snapshot, finished: row.load === 'finished', originalRun: row.run === original,
        visible: row.visible, inert: row.inert, covered: row.covered, instrumentMatches: row.instrument === instrument,
        generationPresent: !!row.generation, framePresent: !!row.frame, open: s.openInApp === true,
        answerOk: row.answer === 'ok', connected: row.connection === 'connected' && !row.disconnected, pieces,
      };
      trace.beforeEvidence.rejected = evidence;
      if (!evidence.instrumentMatches || !evidence.generationPresent || !evidence.framePresent ||
          !evidence.open || !evidence.answerOk || !evidence.connected)
        throw new Error('The submitted finished baseline has invalid page state');
      if (Object.values(pieces).some((piece) => piece.terminal))
        throw new Error('The submitted finished baseline has a terminal Class Separation panel');
      const missing = Object.entries(pieces).filter(([id]) => !panels[id]);
      if (missing.length) {
        if (missing.some(([, piece]) => !piece.region || (!piece.loading && !piece.running)))
          throw new Error('The submitted finished baseline has an invalid Class Separation panel');
        trace.beforeEvidence.pending = evidence;
        delete trace.beforeEvidence.rejected;
        return;
      }
      capture(canvas, panelRegions(), false);
      trace.beforeEvidence.accepted = evidence;
      delete trace.beforeEvidence.rejected;
      resolve.before(row);
      return;
    }
    if (row.snapshot <= trace.baseline) return;
    const index = trace.released ? -1 : rows.push(row) - 1;
    if (index === 0) {
      if (row.covered && row.inert)
        trace.images.cover = capture(canvas, [{ x: 0, y: 0, w: bounds.width, h: bounds.height }]);
      resolve.first({ row, index });
    }
    if (!row.covered || !row.inert) {
      if (!trace.released) {
        trace.released = true;
        const regions = panelRegions();
        if (regions.length === 2) trace.images.replacement = capture(canvas, regions);
        resolve.replacement({ row, index });
      }
      if (row.run !== original && row.load === 'finished') {
        resolve.finished(row);
        return true;
      }
    }
  }).catch((error) => {
    for (const done of Object.values(resolve)) done({ error: String(error) });
  });
  return document;
}

function runAgainBoundary(page) {
  let arm;
  let dispatch;
  let checked;
  let observeNext;
  const armed = new Promise((done) => { arm = done; });
  const sent = new Promise((done) => { dispatch = done; });
  const firstDraw = new Promise((done) => { checked = done; });
  const next = new Promise((done) => { observeNext = done; });
  let first;
  let following;
  const pattern = '**/v0/commands/page.snapshot';
  const route = async (intercept) => {
    if (!first) {
      first = intercept.request();
      arm(first);
      await sent;
    } else if (!following) {
      following = intercept.request();
      observeNext();
      await firstDraw;
    }
    await intercept.continue();
  };
  return { pattern, route, armed, next, dispatch, checked };
}

async function runAgain(page, instrument, original, messages, emit, verify, verifySession, captures) {
  const sameDocument = await page.evaluateHandle(installRunAgainTrace, { instrument, original });
  const traceResult = async (key) => {
    const result = await verify(page.evaluate((name) => window.caliperRunAgainTrace[name], key));
    if (result.error) throw new Error(result.error);
    return result;
  };
  const before = await traceResult('before');
  const validDraw = (row, id) => row.run === id && row.instrument === instrument && row.generation &&
    row.generation === before.generation && row.frame && row.visible && !row.disconnected && !row.covered &&
    !row.inert && row.answer === 'ok' && row.connection === 'connected' &&
    row.panels.class_projection && row.panels.digit_inspector;
  const covered = (row) => row.visible && row.covered && row.inert && row.instrument === instrument &&
    row.generation === before.generation;
  if (!validDraw(before, original)) throw new Error('The old run did not submit both Class Separation panels');
  await page.screenshot({ path: path.join(captures, 'browser-before-run-again.png'), timeout: 0 });
  const boundary = runAgainBoundary(page);
  let extraPage = false;
  const markExtraPage = () => { extraPage = true; };
  page.context().on('page', markExtraPage);
  await page.route(boundary.pattern, boundary.route);
  try {
    // The page issues one read at a time. Any request already dispatched
    // finishes before this intercepted request can reach the route handler.
    const request = await verify(boundary.armed);
    const baseline = await page.evaluate(() => {
      const version = window.caliperBlueprint.debugState().page.snapshots;
      window.caliperRunAgainTrace.baseline = version;
      return version;
    });
    const received = page.waitForResponse((response) => response.request() === request, { timeout: 0 });
    received.catch(() => {});
    const submittedBaseline = await page.evaluate(() => window.caliperRunAgainTrace.beforeEvidence);
    emit({ before: await verifySession(instrument, true), run: original, submittedBaseline });
    const launch = JSON.parse((await verify(messages.next())).value);
    if (launch.state !== 'starting' || launch.change !== 'runner' || !launch.run || launch.run === original)
      throw new Error('The replacement has no native start event');
    // The intercepted request was issued before the action and reaches the app
    // only after the real runner event. Hold the following read for this draw.
    boundary.dispatch();
    const response = await verify(received);
    const envelope = response.ok() && await verify(response.json());
    if (!envelope?.ok) throw new Error('The first post-action snapshot was refused');
    const frame = envelope.result?.frame;
    if (!envelope.result?.open_in_app || envelope.result.instrument !== instrument ||
        frame?.workspace_generation !== before.generation ||
        (frame.run !== launch.run && (frame.run !== original || frame.load?.state !== 'starting')))
      throw new Error('The first post-action snapshot did not carry the pending or replacement run');
    const first = await verify(Promise.race([
      traceResult('first'),
      boundary.next.then(async () => {
        if (await page.evaluate(() => window.caliperBlueprint.debugState().page.snapshots) <= baseline)
          throw new Error('The browser did not apply the first post-action snapshot');
        return traceResult('first');
      }),
    ]));
    if (!covered(first.row))
      throw new Error('The first post-action snapshot drew without the Run Again cover');
    boundary.checked();
    const next = launch.run;
    const replacement = await traceResult('replacement');
    if (!validDraw(replacement.row, next)) throw new Error('Run Again released input before a valid replacement draw');
    const events = JSON.parse((await verify(messages.next())).value);
    if (events.click !== 'run_again_clicked' || events.finish.run !== next ||
        events.launch.run !== next || events.launch.seq !== launch.seq ||
        events.launch.state !== 'starting' || events.finish.state !== 'finished' ||
        events.launch.seq >= events.finish.seq)
      throw new Error('The driver did not supply ordered launch and finish events for the replacement run');
    const finished = await traceResult('finished');
    if (!validDraw(finished, next)) throw new Error('The finished run did not submit both Class Separation panels');
    const trace = await page.evaluate((end) => {
      const { rows, earlyInput, images } = window.caliperRunAgainTrace;
      return { rows: rows.slice(0, end + 1), earlyInput, images };
    }, replacement.index);
    if (extraPage || trace.earlyInput || !trace.images.cover || !trace.images.replacement ||
        !trace.rows.slice(first.index, replacement.index).every(covered) ||
        !await page.evaluate((doc) => doc === document, sameDocument))
      throw new Error('The page did not keep the cover through the first submitted replacement');
    for (const [name, image] of Object.entries(trace.images))
      await writeFile(path.join(captures, `browser-run-again-${name}.png`), Buffer.from(image.split(',')[1], 'base64'));
    await page.screenshot({ path: path.join(captures, 'browser-after-run-again.png'), timeout: 0 });
    const session = await verify(verifySession(instrument, true));
    if (extraPage || !await page.evaluate((doc) => doc === document, sameDocument))
      throw new Error('Run Again did not stay in the original page and document');
    const transition = { rows: trace.rows, cover: first.index, first: replacement.index, valid: true };
    const firstSnapshot = { issuedBeforeAction: true, dispatchedAfterLaunch: launch.seq,
      knownFrame: request.postDataJSON().known_frame, version: envelope.result?.frame_version,
      run: frame.run, load: frame.load?.state };
    return { run: next, covered: false, transition, events, firstSnapshot, before, finished, session };
  } finally {
    boundary.dispatch();
    boundary.checked();
    page.context().off('page', markExtraPage);
    await page.unroute(boundary.pattern, boundary.route).catch(() => {});
    await sameDocument.dispose().catch(() => {});
  }
}

function waitForStoppedPage(page) {
  return page.waitForFunction(() => {
    const notice = document.querySelector('#notice');
    // A visible notice with its status hidden means the page stopped reading snapshots.
    if (notice && !notice.hidden && document.querySelector('#status')?.hidden) {
      throw new Error(`The instrument page reported ${document.querySelector('#heading')?.textContent}`);
    }
  }, null, { timeout: 0 });
}

async function readOnlyPad(page, instrument, captures, writes, verify) {
  if (instrument !== 'stroke_evidence') throw new Error('The read-only link did not name Stroke Evidence');
  const readPad = ({ before, confirm }) => {
    const read = (canvas, s) => {
      const drawing = document.querySelector('#drawing');
      const area = s?.page.panels?.draw_pad?.contentRect;
      if (s?.page.instrument !== 'stroke_evidence' || !s.openInApp || s.status !== 'connected' ||
          s.answer !== 'ok' || s.disconnected || s.replacing || s.page.covered || drawing?.inert !== false ||
          drawing.classList.contains('quiet') || !s.page.uiPieces?.draw_pad?.published || !area?.w || !area.h) return;
      const { workspaceGeneration, run } = s.page;
      if (before && (workspaceGeneration !== before.workspaceGeneration || run !== before.run)) {
        throw new Error('The read-only display changed runs or workspaces during the layout click');
      }
      if (before && s.layoutLocked !== !before.locked) return;
      const bounds = canvas.getBoundingClientRect();
      const region = { x: bounds.x + area.x, y: bounds.y + area.y, w: area.w, h: area.h };
      return { lock: s.page.layoutLockButton, locked: s.layoutLocked, run, workspaceGeneration, region };
    };
    if (confirm) return read(document.querySelector('#canvas'), window.caliperBlueprint?.debugState());
    return window.__panelPixels.afterSubmittedDraw(read);
  };
  const before = await verify(page.evaluate(readPad, {}));
  if (!before.lock || typeof before.locked !== 'boolean') {
    throw new Error('The read-only view omitted its local layout control');
  }
  const canvas = await page.locator('#canvas').boundingBox();
  if (!canvas) throw new Error('The read-only view has no visible canvas');
  const { lock } = before;
  await page.mouse.click(canvas.x + lock.x + lock.w / 2, canvas.y + lock.y + lock.h / 2);
  const after = await verify(page.evaluate(readPad, { before }));
  const still = 'browser-read-only-stroke-evidence.png';
  await page.screenshot({ path: path.join(captures, still), timeout: 0 });
  const confirmed = await page.evaluate(readPad, { before, confirm: true });
  if (!confirmed || JSON.stringify(confirmed.region) !== JSON.stringify(after.region)) {
    throw new Error('The read-only pad changed during the browser capture');
  }
  if (writes.length) throw new Error('The viewer sent a command other than page.snapshot');
  return { instrument, writes, localLayoutChanged: true, noticeEvidence: {
    still, panel: 'draw_pad', viewportCssRect: after.region, inspection: 'required',
  } };
}

async function main() {
  const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i > 0 ? process.argv[i + 1] : d; };
  const web = arg('web'), project = arg('project', 'webgpu'), mode = arg('mode', 'programs');
  const session = process.argv.includes('--session');
  const captures = arg('captures');
  const linux = process.platform === 'linux';
  const { chromium } = createRequire(path.join(web, 'package.json'))('@playwright/test');
  const flags = {
    webgpu: linux
      ? ['--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU', '--use-angle=vulkan', '--disable-vulkan-surface']
      : ['--enable-unsafe-webgpu', '--use-angle=metal'],
    swiftshader: ['--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU', '--use-angle=swiftshader',
      ...(linux ? ['--use-webgpu-adapter=swiftshader'] : [])],
  }[project];
  const input = arg('url') ? null : createInterface({ input: process.stdin, crlfDelay: Infinity });
  const messages = input?.[Symbol.asyncIterator]();
  const emit = (result) => console.log(JSON.stringify(result));
  const out = { project, mode };
  let browser = null;
  let page = null;
  let result = out;
  const lines = [];
  try {
    const url = arg('url') ?? (await messages.next()).value;
    if (!url) throw new Error('The driver did not send the instrument link');
    const instrument = new URL(url).searchParams.get('instrument');
    const original = mode === 'run-again' ? (await messages.next()).value : null;
    browser = await chromium.launch({ headless: true, args: flags, timeout: 0 });
    page = await browser.newPage({ viewport: { width: 1280, height: 800 }, deviceScaleFactor: captures ? 2 : 1 });
    const verifySession = session ? watchSession(page) : null;
    const writes = [];
    if (mode === 'read-only') {
      page.on('request', (request) => {
        const name = new URL(request.url()).pathname;
        if (request.method() === 'POST' && name.startsWith('/v0/commands/') && name !== '/v0/commands/page.snapshot')
          writes.push(name);
      });
    }
    page.on('console', (m) => lines.push(`[${m.type()}] ${redactCredentials(m.text())}`));
    page.on('pageerror', (e) => lines.push(`[pageerror] ${redactCredentials(e.message)}`));
    await page.addInitScript(installPanelPixelProbe, {
      rectKey: 'sceneRect', tolerance: 1,
      submittedDraws: ['read-only', 'run-again'].includes(mode) || (session && ['programs', 'session'].includes(mode)),
    });
    if (linux && mode !== 'not-open') await page.addInitScript(installAdapterProbe);
    const stopped = waitForStoppedPage(page);
    const verify = (operation) => Promise.race([operation, stopped]);
    if (mode === 'session') await page.addInitScript(installDisplayTrace);
    const response = await verify(page.goto(url, { timeout: 0 }));
    if (!response?.ok()) throw new Error('The browser could not load the instrument page');
    if (mode === 'run-again') {
      result = await runAgain(page, instrument, original, messages, emit, verify, verifySession, captures);
    } else if (mode === 'read-only') {
      result = await readOnlyPad(page, instrument, captures, writes, verify);
    } else if (mode === 'not-open') {
      await verify(readNotOpen(page, out));
    } else {
      await verify(readPrograms(page, out, session, instrument));
      if (linux) out.adapter = await verify(readLinuxAdapter(page, project));
      if (verifySession) out.session = await verify(verifySession(instrument, true));
      if (mode === 'session') {
        await verify(page.waitForFunction(() => {
          const s = window.caliperBlueprint?.debugState();
          return s?.status === 'connected' && !s.page.covered && !document.querySelector('#drawing').inert;
        }, null, { timeout: 0 }));
        await page.context().setOffline(true);
        await verify(page.getByText('Disconnected from Caliper server', { exact: true }).waitFor({ timeout: 0 }));
        if (!(await page.locator('#drawing').evaluate((element) => element.inert)))
          throw new Error('The disconnected display accepts input');
        await page.screenshot({ path: path.join(captures, 'browser-session-disconnected.png'), timeout: 0 });
        await page.context().setOffline(false);
        await verify(page.waitForFunction(() => {
          const s = window.caliperBlueprint?.debugState();
          return s?.status === 'connected' && !s.page.covered && !document.querySelector('#drawing').inert;
        }, null, { timeout: 0 }));
        await page.screenshot({ path: path.join(captures, 'browser-session-reconnected.png'), timeout: 0 });
        out.session = await verify(verifySession(instrument, true));
        const sameDocument = await beginDisplayTrace(page);
        emit({ ...out, console: lines.slice(-20) });
        result = { project, mode: 'replacement' };
        const replacement = (await verify(messages.next())).value;
        if (!replacement) return;
        await verify(page.waitForFunction((id) => {
          const s = window.caliperBlueprint?.debugState();
          return s?.page.instrument === id && s.answer === 'ok' && !s.page.covered &&
            [1, 2].includes(s.page.panels?.replacement?.phase) && !document.querySelector('#drawing').inert;
        }, replacement, { timeout: 0 }));
        result.transition = await verify(checkDisplayTransition(page, sameDocument, instrument, replacement, 'instrument'));
        result.session = await verify(verifySession(replacement, true));
        if (captures) await page.screenshot({ path: path.join(captures, 'browser-instrument-replacement.png'), timeout: 0 });
        if (result.session.snapshots <= out.session.snapshots) {
          throw new Error('The open browser session did not read another snapshot');
        }
      }
    }
  } catch (e) {
    result.error = redactCredentials(String(e));
    result.state = await page?.evaluate(() => {
      const s = window.caliperBlueprint?.debugState();
      return s ? { status: s.status, state: s.state, notOpen: s.notOpen, requests: s.requests,
        programs: s.page.programs, panels: s.page.panels,
        submittedBaseline: window.caliperRunAgainTrace?.beforeEvidence } : null;
    }).catch((x) => redactCredentials(String(x)));
  } finally {
    input?.close();
    await browser?.close();
  }
  emit({ ...result, console: lines.slice(-20) });
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) await main();
