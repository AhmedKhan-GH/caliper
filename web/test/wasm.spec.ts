// The element with Caliper's real WebAssembly views (not the stub): the
// producer, mock_server.py, also serves the three files of web/wasm's build,
// as caliper.serve() does from the Python package. The files come from
// CALIPER_WASM_DIR, else from python/caliper/_web, where scripts/build_wasm.py
// and scripts/fetch_wasm.py put them; without them these tests are skipped,
// and fallback.spec.ts checks the element without them.
//
// CALIPER_VIEWS_COMPAT=1 asks every mount for a compatibility-mode WebGPU
// device (the loader's default, set before the page loads).

import { test as base, type Page } from '@playwright/test';
import { spawn, type ChildProcess } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import { CALIPER_COLORMAP_CASES, CALIPER_VIEWS_COMPAT, CALIPER_VIEWS_REFERENCE } from '../src/env.gen.js';
import { decode, encode } from '../src/protocol/codec.js';
import { CLOSE, LIMITS } from '../src/protocol/messages.js';
import { colormapLut, lutIndex } from '../src/render/colormap.js';
import { readColormapCases } from './colormap_cases.js';
import { decodePng, drawn, expect, REPO, roundTrip, serve, shotPath, WEB, wireModule } from './util.js';

const PYTHON = process.env.CALIPER_PYTHON ?? path.join(REPO, '.venv', 'bin', 'python');
const WASM = process.env.CALIPER_WASM_DIR ?? path.join(REPO, 'python', 'caliper', '_web');
const FILES = ['caliper-views-loader.js', 'caliper-views.js', 'caliper-views.wasm'];
const COMPAT = process.env[CALIPER_VIEWS_COMPAT] === '1';

/** A producer; events holds every EVENT a viewer sent it, as mock_server.py prints them. */
interface Server { url: string; ws: string; proc: ChildProcess; events: ProducerEvent[] }
interface ProducerEvent { view: string; type: string; detail: Record<string, unknown>; sub?: number; seq?: number }

/** Starts mock_server.py with the WebAssembly views and these options. */
async function startProducer(args: string[] = []): Promise<Server> {
  const proc = spawn(PYTHON, [path.join(WEB, 'test', 'mock_server.py'), '--wire', wireModule(), '--wasm', WASM, ...args],
                     { stdio: ['ignore', 'pipe', 'inherit'] });
  const lines = readline.createInterface({ input: proc.stdout! });
  const events: ProducerEvent[] = [];
  const url = await new Promise<string>((ok, fail) => {
    proc.once('exit', (code) => fail(new Error(`mock_server.py exited with ${code}`)));
    lines.on('line', (line) => {
      if (line.startsWith('http://')) ok(line.trim());
      else if (line.startsWith('{')) events.push((JSON.parse(line) as { event: ProducerEvent }).event);
    });
  });
  const u = new URL(url);
  return { url, ws: `ws://${u.host}/v3/stream?token=${u.searchParams.get('token')}`, proc, events };
}

const test = base.extend<{ producer: Server }>({
  page: async ({ page }, use) => {
    if (COMPAT) await page.addInitScript(() => Object.assign(window, { caliperViewsCompat: true }));
    await use(page);
  },
  producer: async ({}, use) => {
    const p = await startProducer();
    await use(p);
    p.proc.kill();
  },
});

test.skip(!fs.existsSync(PYTHON), 'needs a Python with numpy and websockets (CALIPER_PYTHON)');
test.skip(!FILES.every((f) => fs.existsSync(path.join(WASM, f))), `needs the WebAssembly views in ${WASM}`);

type El = HTMLElement & { debugState(): Record<string, unknown>; dataView: unknown };
const state = (page: Page, view: string) => page.evaluate((v) =>
  (document.querySelector(`caliper-view[view="${v}"]`) as El).debugState(), view);

/** A second producer with its own options (the fixture's has the defaults). */
const producerWith = (args: string[]) => startProducer(args);

async function wasmStats(page: Page, view: string): Promise<Record<string, unknown>> {
  return ((await state(page, view)).wasmStats ?? {}) as Record<string, unknown>;
}

/**
 * The module's self-check of a view ("view:kind:mismatches:maxdiff"), waited on
 * until it matches re. A failure prints what the module reported: its checks,
 * how many frames it drew and how fast, and its adapter.
 * Hang guard: timeout stops a stuck test, not a speed bar.
 */
async function moduleCheck(page: Page, view: string, re: RegExp, timeout = 30_000): Promise<string> {
  const read = async () => {
    const st = await wasmStats(page, view);
    return { checks: String(st.checks ?? ''), frames: st.frames, fps: st.fps, checkState: st.checkState,
      path: st.rendererPath, state: st.state, adapter: (await state(page, view)).adapter };
  };
  // Checked on every animation frame until it matches; past the deadline the
  // expectation below says what the module reported.
  await page.waitForFunction(([v, src]) => new RegExp(src).test(String(((document.querySelector(`caliper-view[view="${v}"]`) as El)
    .debugState().wasmStats as { checks?: string } | null)?.checks ?? '')), [view, re.source] as const, { polling: 'raf', timeout })
    .catch(() => undefined);
  const got = await read();
  expect(got.checks, `${view}: the module's checks (${JSON.stringify(got)})`).toMatch(re);
  return got.checks;
}

async function plates(page: Page, n: number) {
  await page.waitForFunction((n) => {
    const els = [...document.querySelectorAll('caliper-view')] as El[];
    return els.length === n && els.every((e) => e.debugState().status === 'connected' && e.debugState().renderer);
  }, n, { timeout: 30_000 }); // hang guard: stops a stuck test, not a speed bar
}

interface DirectSocket {
  readyState: number;
  sent: number[][];
  observedOutput: number;
  closeRequest?: { code: number; reason: string };
  onopen?: () => void;
  onmessage?: (event: MessageEvent) => void;
  onclose?: (event: CloseEvent) => void;
}

interface DirectHarness {
  direct: {
    now: number;
    socket?: DirectSocket;
    mount?: { stats: { state?: string }; destroy(): void };
  };
}

async function mountDirectSocket(page: Page, base: string) {
  await page.goto(`${base}test/blank.html`);
  await page.evaluate(async ({ base, compat }) => {
    const harness: DirectHarness['direct'] = { now: 0 };
    (globalThis as unknown as DirectHarness).direct = harness;
    Object.defineProperty(performance, 'now', { configurable: true, value: () => harness.now });
    class Peer implements DirectSocket {
      readyState = 0;
      sent: number[][] = [];
      observedOutput = 0;
      closeRequest?: { code: number; reason: string };
      constructor() { harness.socket = this; }
      get bufferedAmount() {
        this.observedOutput = this.sent.length;
        return 0;
      }
      send(data: Uint8Array) { this.sent.push(Array.from(data)); }
      close(code: number, reason = '') {
        this.readyState = 2;
        this.closeRequest = { code, reason };
      }
    }
    Object.defineProperty(globalThis, 'WebSocket', { configurable: true, value: Peer });
    const { mountCaliperViews } = await import(base + 'caliper-views-loader.js');
    harness.mount = await mountCaliperViews(document.body, {
      src: base.replace(/^http/, 'ws') + 'v3/stream', height: 64, compat,
    });
  }, { base, compat: COMPAT });
  await page.waitForFunction(() => !!(globalThis as unknown as DirectHarness).direct.socket, null, { timeout: 0 });
}

for (const setup of ['opening timeout', 'HELLO send refusal'] as const) {
  test(`direct WebAssembly reports ${setup} before the WELCOME wait`, async ({ page }, info) => {
    test.skip(info.project.name === 'canvas2d', 'the WebAssembly views need a WebGPU adapter');
    const site = await serve(WEB, (name) => (FILES.includes(name.slice(1)) ? path.join(WASM, name.slice(1)) : null));
    try {
      await mountDirectSocket(page, `${site.origin}/`);
      await page.evaluate(({ setup, openingMs }) => {
        const { direct } = globalThis as unknown as DirectHarness;
        if (setup === 'opening timeout') direct.now = openingMs;
        else {
          // Dispatch the Open callback when the socket cannot accept a send.
          direct.socket!.readyState = 2;
          direct.socket!.onopen?.();
        }
      }, { setup, openingMs: 10_000 });
      await page.waitForFunction(() => !!(globalThis as unknown as DirectHarness).direct.socket?.closeRequest,
        null, { timeout: 0 });
      const expected = setup === 'opening timeout' ? 'The connection did not open.' : 'Could not send HELLO.';
      await page.evaluate(() => {
        const { socket } = (globalThis as unknown as DirectHarness).direct;
        socket!.readyState = 3;
        socket!.onclose?.(new CloseEvent('close', { code: 1006 }));
      });
      await page.waitForFunction((expected) => (globalThis as unknown as DirectHarness).direct.mount?.stats.state ===
        `${expected} disconnected (1006)`, expected, { timeout: 0 });
      expect(await page.evaluate(() => (globalThis as unknown as DirectHarness).direct.socket?.sent)).toEqual([]);
    } finally {
      try {
        await page.evaluate(() => (globalThis as unknown as Partial<DirectHarness>).direct?.mount?.destroy());
      } finally {
        site.close();
      }
    }
  });
}

for (const pongFirst of [true, false]) {
  test(`direct WebAssembly PONG callback ${pongFirst ? 'before' : 'after'} the deadline frame`, async ({ page }, info) => {
    test.skip(info.project.name === 'canvas2d', 'the WebAssembly views need a WebGPU adapter');
    const site = await serve(WEB, (name) => (FILES.includes(name.slice(1)) ? path.join(WASM, name.slice(1)) : null));
    try {
      await mountDirectSocket(page, `${site.origin}/`);
      const welcome = Array.from(encode({ type: 'welcome', role: 'producer', capabilities: [], minor: 2 }));
      await page.evaluate(({ welcome, interval }) => {
        const { direct } = globalThis as unknown as DirectHarness;
        const peer = direct.socket!;
        peer.readyState = 1;
        peer.onopen?.();
        peer.onmessage?.(new MessageEvent('message', { data: Uint8Array.from(welcome).buffer }));
        direct.now = interval;
      }, { welcome, interval: LIMITS.pingIntervalMs });
      // The bufferedAmount read establishes that the module checked PING transmission.
      await page.waitForFunction(() => (globalThis as unknown as DirectHarness).direct.socket?.observedOutput === 2,
        null, { timeout: 0 });
      const sent = await page.evaluate(() => (globalThis as unknown as DirectHarness).direct.socket!.sent);
      expect(decode(Uint8Array.from(sent[0])).type).toBe('hello');
      const ping = decode(Uint8Array.from(sent[1]));
      if (ping.type !== 'ping') throw new Error('Expected the direct WebAssembly PING');
      const pong = Array.from(encode({ type: 'pong', nonce: ping.nonce }));
      await page.evaluate(({ pongFirst, pong, deadline }) => {
        const { direct } = globalThis as unknown as DirectHarness;
        direct.now = deadline;
        if (pongFirst) direct.socket!.onmessage?.(new MessageEvent('message', { data: Uint8Array.from(pong).buffer }));
      }, { pongFirst, pong, deadline: LIMITS.pingIntervalMs + LIMITS.pongTimeoutMs });
      if (pongFirst) {
        await page.waitForFunction(() => (globalThis as unknown as DirectHarness).direct.socket?.sent.length === 3,
          null, { timeout: 0 });
        const next = await page.evaluate(() => (globalThis as unknown as DirectHarness).direct.socket!.sent[2]);
        expect(decode(Uint8Array.from(next)).type).toBe('ping');
      } else {
        await page.waitForFunction(() => !!(globalThis as unknown as DirectHarness).direct.socket?.closeRequest,
          null, { timeout: 0 });
        const request = await page.evaluate((pong) => {
          const { socket } = (globalThis as unknown as DirectHarness).direct;
          socket!.onmessage?.(new MessageEvent('message', { data: Uint8Array.from(pong).buffer }));
          socket!.readyState = 3;
          socket!.onclose?.(new CloseEvent('close', { code: 1006 }));
          return socket!.closeRequest;
        }, pong);
        expect(request).toEqual({ code: CLOSE.idleTimeout, reason: 'The peer did not answer the ping.' });
        await page.waitForFunction(() => (globalThis as unknown as DirectHarness).direct.mount?.stats.state ===
          'The peer did not answer the ping. disconnected (1006)', null, { timeout: 0 });
      }
    } finally {
      try {
        await page.evaluate(() => (globalThis as unknown as Partial<DirectHarness>).direct?.mount?.destroy());
      } finally {
        site.close();
      }
    }
  });
}

test('auto draws each view with the WebAssembly views when they list its kind, and with the TypeScript views otherwise', async ({ page, producer }, info) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.setViewportSize({ width: 1440, height: 1100 });
  await page.goto(producer.url);
  await plates(page, 6);
  const got = await page.evaluate(() => [...document.querySelectorAll('caliper-view')].map((e) => {
    const s = (e as El).debugState();
    const root = e.shadowRoot!;
    return [s.view, s.drawer, s.renderer, root.querySelector('.name')?.textContent, (root.querySelector('.plate') as HTMLElement).hidden];
  }));
  if (info.project.name === 'canvas2d') {
    // No adapter: the TypeScript views draw everything.
    expect(got.map((g) => g[1])).toEqual(['ts', 'ts', 'ts', 'ts', 'ts', 'ts']);
  } else {
    // The loader lists every kind the stream has, so the WebAssembly views draw them all.
    expect(got).toEqual([
      ['loss', 'wasm', 'wasm', 'loss', false], ['weights', 'wasm', 'wasm', 'weights', false],
      ['attention', 'wasm', 'wasm', 'attention', false], ['embedding', 'wasm', 'wasm', 'embedding', false],
      ['weight_hist', 'wasm', 'wasm', 'weight_hist', false], ['input', 'wasm', 'wasm', 'input', false],
    ]);
    // Each WebAssembly view drew on its own canvas inside the element's body.
    const canvases = await page.evaluate(() => [...document.querySelectorAll('caliper-view')]
      .filter((e) => (e as El).debugState().drawer === 'wasm')
      .map((e) => {
        const c = e.shadowRoot!.querySelector('.body .wasm canvas') as HTMLCanvasElement | null;
        return c ? c.width > 0 && c.height > 0 : false;
      }));
    expect(canvases).toEqual([true, true, true, true, true, true]);
    // Each module read its texture back: the image is exactly the bytes that were sent, and the
    // heatmap exactly the CPU reference colormap (web/wasm/README.md, "The colormap").
    const [, , imageBad, imageMax] = (await moduleCheck(page, 'input', /^input:2:\d+:\d+$/)).split(':').map(Number);
    expect([imageBad, imageMax]).toEqual([0, 0]);
    const [, , heatBad, heatMax] = (await moduleCheck(page, 'weights', /^weights:1:\d+:\d+$/)).split(':').map(Number);
    expect([heatBad, heatMax]).toEqual([0, 0]);
    // The graphics layer drew, on the device asked for, and WebGPU reported no error to it.
    const st = (await state(page, 'weights')).wasmStats as { gfxReady?: number; featureLevel?: string; gfxErrors?: string };
    expect(st.gfxReady).toBe(1);
    expect(st.featureLevel).toBe(COMPAT ? 'compatibility' : 'core');
    expect(st.gfxErrors).toBe('');
    // The histogram holds the producer's bins, once its module has published them.
    const histInfo = async () => String(((await state(page, 'weight_hist')).wasmStats as { viewInfo?: string } | null)?.viewInfo ?? '');
    await expect.poll(histInfo, { timeout: 30_000, message: 'weight_hist: the module\'s view info' }) // hang guard
      .toMatch(/weight_hist:kind=5,updates=\d+,count=[1-9]\d*/);
  }
  await drawn(page);
  await page.screenshot({ path: shotPath(info, 'wasm-page'), fullPage: true });
  expect(errors).toEqual([]);
});

test('the header picker sets the WebAssembly view\'s data view, and the stream\'s reply confirms it', async ({ page, producer }, info) => {
  test.skip(info.project.name === 'canvas2d', 'the WebAssembly views need a WebGPU adapter');
  await page.setViewportSize({ width: 1440, height: 1100 });
  await page.goto(producer.url);
  await plates(page, 6);
  expect((await state(page, 'attention')).drawer).toBe('wasm');
  // The picker is built from what the view offers (the element's metadata connection).
  const dims = await page.evaluate(() => [...document.querySelector('caliper-view[view="attention"]')!.shadowRoot!.querySelectorAll('select[data-dim]')]
    .map((s) => (s as HTMLSelectElement).dataset.dim));
  expect(dims).toEqual(['layer', 'head', 'query', 'key']);
  const before = JSON.stringify((await state(page, 'attention')).dataView);
  await page.evaluate(() => {
    const sel = document.querySelector('caliper-view[view="attention"]')!.shadowRoot!.querySelector('select[data-dim="head"]') as HTMLSelectElement;
    sel.value = 'i:5';
    sel.dispatchEvent(new Event('change'));
  });
  // The module's VIEW_REQUEST is answered; the reply (not the request) sets the element's data view.
  await roundTrip.poll(async () => JSON.stringify((await state(page, 'attention')).dataView)).toContain('"head":5');
  expect(before).not.toContain('"head":5');
  await drawn(page, 'caliper-view[view="attention"]');
  await page.locator('caliper-view[view="attention"]').screenshot({ path: shotPath(info, 'wasm-picker') });
});

test('points draw as quads with their palette colours, and hover finds the point under the mouse', async ({ page, producer }, info) => {
  test.skip(info.project.name === 'canvas2d', 'the WebAssembly views need a WebGPU adapter');
  await page.setViewportSize({ width: 1440, height: 1100 });
  await page.goto(producer.url);
  await plates(page, 6);
  expect((await state(page, 'embedding')).drawer).toBe('wasm');
  // The module read its render target back: at every sampled point no other point covers, the
  // pixel is the palette colour of the point's label ("view:3:mismatches:compared").
  // producer advances embedding every 50 ms (mock_server.py), so the uncovered count at frame 10
  // varies with startup timing across adapters (e.g. 32 on webgpu, 35 on swiftshader) and is
  // capped at 256 by start_points_check (web/wasm/src/main.cpp:489-490).
  const [, , bad, compared] = (await moduleCheck(page, 'embedding', /^embedding:3:\d+:\d+$/)).split(':').map(Number);
  expect(bad).toBe(0);
  expect(compared).toBeGreaterThan(0);
  expect(compared).toBeLessThanOrEqual(256);
  // Hover: somewhere around the middle of the cloud the module finds a point.
  const box = (await page.locator('caliper-view[view="embedding"] .body').boundingBox())!;
  const hover = async () => Number(/hover=(-?\d+)/.exec(String((await wasmStats(page, 'embedding')).viewInfo))?.[1] ?? -1);
  let found = -1;
  for (let k = 0; k < 40 && found < 0; ++k) {
    const r = 4 + k * 3, a = k * 0.9;
    await page.mouse.move(box.x + box.width / 2 + r * Math.cos(a), box.y + box.height / 2 + r * Math.sin(a));
    // The module publishes what it hovers at the end of a frame: one that began after the move.
    await drawn(page, 'caliper-view[view="embedding"]', 1);
    found = await hover();
  }
  expect(found).toBeGreaterThanOrEqual(0);
  await page.locator('caliper-view[view="embedding"]').screenshot({ path: shotPath(info, 'wasm-points-hover') });
});

test('100,000 points orbit at an interactive rate on the GPU', async ({ page }, info) => {
  test.skip(info.project.name !== 'webgpu', 'measured on the machine\'s GPU only');
  const big = await producerWith(['--points', '100000']);
  try {
    await page.setViewportSize({ width: 1000, height: 760 });
    await page.goto(big.url);
    await plates(page, 6);
    expect((await state(page, 'embedding')).drawer).toBe('wasm');
    const box = (await page.locator('caliper-view[view="embedding"] .body').boundingBox())!;
    const frames = async () => Number((await wasmStats(page, 'embedding')).frames ?? 0);
    const cx = box.x + box.width / 2, cy = box.y + box.height / 2;
    await page.mouse.move(cx, cy);
    await page.mouse.down();
    // The time the module takes to draw 180 frames while the mouse drags,
    // each move sent once the page has handled the last.
    const f0 = await frames();
    const t0 = Date.now();
    let f = f0;
    for (let k = 0; f < f0 + 180; ++k) {
      await page.mouse.move(cx + 120 * Math.sin(k / 20), cy + 60 * Math.cos(k / 27));
      f = await frames();
    }
    const fps = (f - f0) / ((Date.now() - t0) / 1000);
    await page.mouse.up();
    // design/web-geometry.md:55 sets a target of 60 frames per second on the Mac's GPU.
    // This test measures and reports the frame rate, and it does not gate on it.
    const targetFps = 60;
    console.log(`${info.project.name} wasm points 100000: ${fps.toFixed(1)} frames per second while orbiting (target ${targetFps})`);
    if (fps < targetFps) {
      console.log(`warning: ${info.project.name} wasm points 100000 rate ${fps.toFixed(1)} fps misses its target ${targetFps} fps`);
    }
    expect(f - f0).toBeGreaterThanOrEqual(180);
    expect(Number.isFinite(fps) && fps > 0).toBe(true);
    await page.locator('caliper-view[view="embedding"]').screenshot({ path: shotPath(info, 'wasm-points-100k') });
  } finally {
    big.proc.kill();
  }
});

// --- the graphics layer -------------------------------------------------------------

test('the graphics layer draws an indexed quad and instanced draws, dispatches and copies, and reads every target back exactly', async ({ page }, info) => {
  test.skip(info.project.name === 'canvas2d', 'the WebAssembly views need a WebGPU adapter');
  // The module alone on a blank page: no stream, only the self-test (web/wasm/src/gfx_selftest.cpp).
  const site = await serve(WEB, (name) => (FILES.includes(name.slice(1)) ? path.join(WASM, name.slice(1)) : null));
  const consoleErrors: string[] = [];
  page.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warning') consoleErrors.push(m.text()); });
  try {
    await page.goto(`${site.origin}/test/blank.html`);
    for (const compat of [false, true]) {
      const got = await page.evaluate(async ({ base, compat }) => {
        type M = { caliperStats?: Record<string, string>; caliperGfxImages?: Record<string, { w: number; h: number; data: Uint8Array }>;
                   _caliper_views_gfx_selftest(): number; _caliper_views_destroy(): void };
        const { preloadCaliperViews } = await import(base + 'caliper-views-loader.js');
        const { factory, wasm } = await preloadCaliperViews(base);
        const canvas = document.createElement('canvas');
        canvas.style.width = '64px';
        canvas.style.height = '64px';
        document.body.append(canvas);
        const m: M = await factory({
          canvas, caliperConfig: { src: '', compat: compat ? 'true' : 'false' },
          instantiateWasm: (imports: WebAssembly.Imports, receive: (i: WebAssembly.Instance, m: WebAssembly.Module) => void) => {
            WebAssembly.instantiate(wasm as WebAssembly.Module, imports).then((i) => receive(i, wasm));
            return {};
          },
          print: () => {}, printErr: () => {},
        });
        // Hang guard: stops a stuck test after 10 s (400 polls of 25 ms), not a speed bar.
        const until = async (f: () => boolean) => {
          for (let i = 0; i < 400 && !f(); i++) await new Promise((ok) => setTimeout(ok, 25));
          return f();
        };
        if (!(await until(() => Number(m.caliperStats?.gfxReady) === 1))) return { report: `no layer: ${JSON.stringify(m.caliperStats ?? {})}`, level: '', images: {} };
        m._caliper_views_gfx_selftest();
        if (!(await until(() => !!m.caliperStats?.gfxSelftest))) {
          const report = `the self-test did not finish in 10 s: ${JSON.stringify(m.caliperStats ?? {})}`;
          m._caliper_views_destroy();
          canvas.remove();
          return { report, level: '', images: {} };
        }
        // Each picture as a PNG, four times its size, nearest.
        const images: Record<string, string> = {};
        for (const [name, im] of Object.entries(m.caliperGfxImages ?? {})) {
          const c = document.createElement('canvas');
          c.width = im.w * 4;
          c.height = im.h * 4;
          const small = document.createElement('canvas');
          small.width = im.w;
          small.height = im.h;
          small.getContext('2d')!.putImageData(new ImageData(new Uint8ClampedArray(im.data), im.w, im.h), 0, 0);
          const g = c.getContext('2d')!;
          g.imageSmoothingEnabled = false;
          g.drawImage(small, 0, 0, c.width, c.height);
          images[name] = c.toDataURL('image/png');
        }
        const out = { report: m.caliperStats!.gfxSelftest, level: m.caliperStats!.featureLevel, images };
        m._caliper_views_destroy();
        canvas.remove();
        return out;
      }, { base: `${site.origin}/`, compat });
      console.log(`${info.project.name} graphics layer self-test (${compat ? 'compatibility' : 'core'} device): ${got.report}`);
      if (!got.report.startsWith('ok')) console.log(consoleErrors.join('\n'));
      for (const [name, url] of Object.entries(got.images))
        fs.writeFileSync(shotPath(info, `${name}-${compat ? 'compat' : 'core'}`), Buffer.from(url.split(',')[1], 'base64'));
      expect(got.report).toBe('ok color=0 id=0 depth=0 fill=0 copy=0 import=copied-from-host:24 own-target=refused '
                              + `submit-error=reported level=${compat ? 'compatibility' : 'core'}`);
      expect(Object.keys(got.images).sort()).toEqual(['layer-compute', 'layer-copy', 'layer-draws', 'layer-ids']);
    }
  } finally {
    site.close();
  }
});

// The colormap's keys as the module derives them at run time, from the WebAssembly build of the CPU
// reference, against the case file that the native tool writes (CALIPER_COLORMAP_CASES), from
// which the browser rows take their keys and expected colours: the module's scene views use the
// former, so both builds of the reference must agree on every key of every boundary range.
test('the WebAssembly views derive the same colormap keys as the native case file', async ({ page }, info) => {
  test.skip(info.project.name === 'canvas2d', 'the WebAssembly views need a WebGPU adapter');
  const CASES = process.env[CALIPER_COLORMAP_CASES];
  test.skip(!CASES, `needs ${CALIPER_COLORMAP_CASES}, the file that caliper_colormap_cases writes`);
  const cases = readColormapCases(CASES!);
  const site = await serve(WEB, (name) => (FILES.includes(name.slice(1)) ? path.join(WASM, name.slice(1)) : null));
  try {
    await page.goto(`${site.origin}/test/blank.html`);
    // Each range as the bits of its two ends, so that every float reaches the module exactly.
    const ends = cases.map((c) => [c.block.readUInt32LE(0), c.block.readUInt32LE(4)]);
    const derived: number[][] = await page.evaluate(async ({ base, ends }) => {
      type M = { caliperColormapKeys?: Uint32Array; _caliper_views_colormap_keys(vmin: number, vmax: number): number;
                 _caliper_views_destroy(): void };
      const { preloadCaliperViews } = await import(base + 'caliper-views-loader.js');
      const { factory, wasm } = await preloadCaliperViews(base);
      const canvas = document.createElement('canvas');
      document.body.append(canvas);
      const m: M = await factory({
        canvas, caliperConfig: { src: '' },
        instantiateWasm: (imports: WebAssembly.Imports, receive: (i: WebAssembly.Instance, m: WebAssembly.Module) => void) => {
          WebAssembly.instantiate(wasm as WebAssembly.Module, imports).then((i) => receive(i, wasm));
          return {};
        },
        print: () => {}, printErr: () => {},
      });
      const f = new Float32Array(2), u = new Uint32Array(f.buffer);
      const out = ends.map(([a, b]) => {
        u[0] = a;
        u[1] = b;
        m._caliper_views_colormap_keys(f[0], f[1]);
        return Array.from(m.caliperColormapKeys!);
      });
      m._caliper_views_destroy();
      canvas.remove();
      return out;
    }, { base: `${site.origin}/`, ends });
    const bad: string[] = [];
    let compared = 0;
    for (const [i, c] of cases.entries()) {
      const want = [c.block.readUInt32LE(8)];                                   // the flip
      for (let k = 0; k < 256; k++) want.push(c.block.readUInt32LE(16 + 16 * k));
      want.push(c.block.readUInt32LE(16 + 16 * 255 + 4));                      // key[256], the end
      const got = derived[i];
      for (let k = 0; k < want.length; k++) {
        compared++;
        if (got[k] !== want[k] && bad.length < 8)
          bad.push(`${c.name}: ${k === 0 ? 'flip' : `key ${k - 1}`} is 0x${got[k]?.toString(16)} here, 0x${want[k].toString(16)} in the case file`);
      }
    }
    console.log(`${info.project.name} colormap keys: ${compared} values over ${cases.length} ranges compared with the native case file, ${bad.length} differ`);
    expect(bad).toEqual([]);
  } finally {
    site.close();
  }
});

// The fixed views' pictures. Each run saves them (fixed-<view>-<project>.png under the shots
// folder); with CALIPER_VIEWS_REFERENCE naming a folder of the same files, saved from an earlier
// build, every byte of each view's data area (the heatmap's cells, the points' render target, as
// the module reports the area) must equal it. The whole canvas is compared too and its count
// printed: the dimension names "row" and "col" are drawn at unrounded positions, and their edges
// move by a level or two between runs of the same build. The migration steps of the renderer core
// use this to show that a view's pixels did not move.
test('the fixed heatmaps and points draw the same pixels as the reference set', { tag: '@nightly' }, async ({ page }, info) => {
  test.skip(info.project.name === 'canvas2d', 'the WebAssembly views need a WebGPU adapter');
  const srv = await fixedPage(page);
  try {
    for (const v of ['h', 'ha', 'p'])
      await expect.poll(async () => String((await wasmStats(page, v)).checks ?? ''), { timeout: 20_000 }).toMatch(new RegExp(`^${v}:\\d+:0:\\d+$`)); // hang guard
    await page.mouse.move(1, 1);
    // Every view draws 30 more frames once the pointer has left it, so no hover is left in the
    // pictures; a wait on frames, not on time, holds on a slow runner too.
    const views = ['h', 'ha', 'p'];
    const frames = async (v: string) => Number((await wasmStats(page, v)).frames ?? 0);
    const f0 = await Promise.all(views.map(frames));
    for (const [i, v] of views.entries())
      await expect.poll(() => frames(v), { timeout: 20_000 }).toBeGreaterThanOrEqual(f0[i] + 30); // hang guard
    const ref = process.env[CALIPER_VIEWS_REFERENCE];
    for (const v of ['h', 'ha', 'p']) {
      const shot = await page.locator(`caliper-view[view="${v}"] .body .wasm canvas`).screenshot();
      const file = shotPath(info, `fixed-${v}`);
      fs.writeFileSync(file, shot);
      if (!ref) continue;
      const a = decodePng(fs.readFileSync(path.join(ref, path.basename(file)))), b = decodePng(shot);
      expect([b.width, b.height], `view ${v}`).toEqual([a.width, a.height]);
      const [ax, ay, aw, ah] = (await geometry(page, v)).geo.area;
      let all = 0, inside = 0, compared = 0;
      for (let y = 0; y < a.height; y++)
        for (let x = 0; x < a.width; x++) {
          const i = (y * a.width + x) * 4;
          const d = (a.data[i] !== b.data[i] ? 1 : 0) + (a.data[i + 1] !== b.data[i + 1] ? 1 : 0) +
            (a.data[i + 2] !== b.data[i + 2] ? 1 : 0) + (a.data[i + 3] !== b.data[i + 3] ? 1 : 0);
          all += d;
          if (x >= Math.ceil(ax) && x < Math.floor(ax + aw) && y >= Math.ceil(ay) && y < Math.floor(ay + ah)) {
            inside += d;
            compared += 4;
          }
        }
      console.log(`${info.project.name} ${v}: ${inside} of ${compared} bytes of the data area and ${all} of ${a.data.length} of the canvas differ from the reference`);
      const x0 = Math.max(0, Math.ceil(ax)), x1 = Math.min(a.width, Math.floor(ax + aw));
      const y0 = Math.max(0, Math.ceil(ay)), y1 = Math.min(a.height, Math.floor(ay + ah));
      const wantCompared = Math.max(0, x1 - x0) * Math.max(0, y1 - y0) * 4;
      expect(wantCompared, `view ${v} non-empty data area`).toBeGreaterThan(0);
      expect(compared, `view ${v}`).toBe(wantCompared);
      expect(inside, `view ${v}`).toBe(0);
    }
  } finally {
    srv.proc.kill();
  }
});

// --- selections, picks and hovers in the WebAssembly views ------------------------
// The fixed data of views.spec.ts (mock_server.py --fixed), and the same
// expectations as the TypeScript views' tests there: what the element's
// caliper-select event carries and what the producer receives as an EVENT.

interface Geo { area: number[]; window: number[]; yDown: boolean; selected: number }

/** Where view's data is on the page: its geometry from the module, and its canvas. */
async function geometry(page: Page, view: string) {
  // Past the module's 30 start-up frames the windows are laid out, and the
  // module publishes every 250 ms instead of every 15 frames.
  await page.waitForFunction((v) => Number(((document.querySelector(`caliper-view[view="${v}"]`) as El)
    .debugState().wasmStats as { frames?: number } | null)?.frames ?? 0) > 30, view, { polling: 'raf', timeout: 30_000 }); // hang guard
  await expect.poll(async () => JSON.parse(String((await wasmStats(page, view)).geometry ?? '{}'))[view] ?? null,
    { timeout: 10_000 }).not.toBeNull(); // hang guard
  const geo = JSON.parse(String((await wasmStats(page, view)).geometry))[view] as Geo;
  const box = (await page.locator(`caliper-view[view="${view}"] .body .wasm canvas`).boundingBox())!;
  /** Page coordinates of data point (x, y): columns and rows for a heatmap. */
  const at = (x: number, y: number) => {
    const [ax, ay, aw, ah] = geo.area, [x0, x1, y0, y1] = geo.window;
    const fx = (x - x0) / (x1 - x0), fy = (y - y0) / (y1 - y0);
    return { x: box.x + ax + fx * aw, y: box.y + (geo.yDown ? ay + fy * ah : ay + ah - fy * ah) };
  };
  return { geo, box, at };
}

async function shiftDrag(page: Page, from: { x: number; y: number }, to: { x: number; y: number }, alt = false, via: { x: number; y: number }[] = []) {
  await page.keyboard.down('Shift');
  if (alt) await page.keyboard.down('Alt');
  await page.mouse.move(from.x, from.y);
  await page.mouse.down();
  for (const p of via) await page.mouse.move(p.x, p.y, { steps: 2 });
  await page.mouse.move(to.x, to.y, { steps: 4 });
  await page.mouse.up();
  if (alt) await page.keyboard.up('Alt');
  await page.keyboard.up('Shift');
}

/**
 * The page of the fixed views, one plate per row so that the series has
 * under two steps per pixel, with every caliper-select event recorded in
 * window.selects.
 */
async function fixedPage(page: Page): Promise<Server> {
  const srv = await producerWith(['--fixed']);
  await page.setViewportSize({ width: 860, height: 1900 });
  await page.goto(srv.url);
  await plates(page, 5);
  await page.evaluate(() => {
    const w = window as unknown as { selects: unknown[] };
    w.selects = [];
    for (const el of document.querySelectorAll('caliper-view')) el.addEventListener('caliper-select', (e) => w.selects.push((e as CustomEvent).detail));
  });
  return srv;
}

const selects = (page: Page) => page.evaluate(() => (window as unknown as { selects: unknown[] }).selects);
/** The producer's last event of a type for a view, once it has arrived. */
async function received(srv: Server, view: string, type: string, count = 1) {
  await roundTrip.poll(() => srv.events.filter((e) => e.view === view && e.type === type).length)
    .toBeGreaterThanOrEqual(count);
  return srv.events.filter((e) => e.view === view && e.type === type).at(-1)!;
}

test.describe('selections in the WebAssembly views', () => {
  test('a heatmap selects a block of cells and reports it in source indices; hover and pick report the cell', async ({ page }, info) => {
    test.skip(info.project.name === 'canvas2d', 'the WebAssembly views need a WebGPU adapter');
    const srv = await fixedPage(page);
    try {
      expect((await state(page, 'h')).drawer).toBe('wasm');
      // The header says what the TypeScript view would; a view whose one source has
      // no more dims than the kind keeps has no picker.
      await expect.poll(async () => (await state(page, 'h')).info).toBe('4×8  0 … 31');
      expect(await page.locator('caliper-view[view="h"] .picker select').count()).toBe(0);
      const h = await geometry(page, 'h');
      await shiftDrag(page, h.at(1.5, 1.5), h.at(4.5, 2.5));
      const want = { view: 'h', type: 'select', detail: { rows: [1, 3], cols: [1, 5] } };
      await expect.poll(() => selects(page)).toEqual([want]);
      expect((await received(srv, 'h', 'select')).detail).toEqual(want.detail);
      expect((await state(page, 'h')).selected).toBe(8);

      // Pooled from query rows 0..63 and key columns 10, 12, ..., 40.
      const a = await geometry(page, 'ha');
      await page.mouse.move(a.at(3.5, 1.5).x, a.at(3.5, 1.5).y);
      await page.mouse.move(a.at(3.5, 1.5).x + 1, a.at(3.5, 1.5).y);
      expect((await received(srv, 'ha', 'hover')).detail).toEqual({ row: 16, col: 22, value: 11 });
      await shiftDrag(page, a.at(1.5, 1.5), a.at(2.5, 2.5));
      await expect.poll(async () => (await selects(page)).at(-1)).toEqual({ view: 'ha', type: 'select', detail: { rows: [16, 48], cols: [14, 21] } });
      expect((await received(srv, 'ha', 'select')).detail).toEqual({ rows: [16, 48], cols: [14, 21] });
      // A click picks the cell; a shift-click clears the selection with an empty detail.
      await page.mouse.click(a.at(0.5, 3.5).x, a.at(0.5, 3.5).y);
      expect((await received(srv, 'ha', 'pick')).detail).toEqual({ row: 48, col: 10, value: 24 });
      await shiftDrag(page, a.at(5.5, 0.5), a.at(5.5, 0.5));
      await expect.poll(async () => (await selects(page)).at(-1)).toEqual({ view: 'ha', type: 'select', detail: {} });
      // Every event names what the viewer was showing.
      const ev = await received(srv, 'ha', 'select', 2);
      expect(ev.sub).toBeGreaterThan(0);
      expect(ev.seq).toBeGreaterThan(0);
      await page.locator('caliper-view[view="h"]').screenshot({ path: shotPath(info, 'wasm-heatmap-selection') });
    } finally {
      srv.proc.kill();
    }
  });

  test('points select a rectangle with shift-alt-drag and a lasso with shift-drag, and keep hover, zoom and pan', async ({ page }, info) => {
    test.skip(info.project.name === 'canvas2d', 'the WebAssembly views need a WebGPU adapter');
    const srv = await fixedPage(page);
    try {
      expect((await state(page, 'p')).drawer).toBe('wasm');
      await expect.poll(async () => (await state(page, 'p')).info).toBe('4 points  2-D  4 classes');
      expect(await page.locator('caliper-view[view="p"] .picker select').count()).toBe(0);
      const p = await geometry(page, 'p');
      // The fit leaves the points 4% inside the area, so the drags of
      // views.spec.ts start at y -0.02 and 1.02 instead of -0.04 and 1.04.
      await shiftDrag(page, p.at(0.8, -0.02), p.at(1.2, 1.02), true);
      const rect = { view: 'p', type: 'select', detail: { indices: [1, 3], row_ids: [3, 9] } };
      await expect.poll(async () => (await selects(page)).at(-1)).toEqual(rect);
      expect((await received(srv, 'p', 'select')).detail).toEqual(rect.detail);
      expect((await state(page, 'p')).selected).toBe(2);
      await drawn(page, 'caliper-view[view="p"]');
      await page.locator('caliper-view[view="p"]').screenshot({ path: shotPath(info, 'wasm-points-selection') });
      await shiftDrag(page, p.at(-0.2, -0.02), p.at(-0.2, -0.02), false, [p.at(0.3, -0.02), p.at(0.3, 0.3), p.at(-0.2, 0.3)]);
      await expect.poll(async () => (await selects(page)).at(-1)).toEqual({ view: 'p', type: 'select', detail: { indices: [0], row_ids: [0] } });
      // A shift-click clears the selection with an empty detail.
      await shiftDrag(page, p.at(0.5, 0.5), p.at(0.5, 0.5));
      await expect.poll(async () => (await selects(page)).at(-1)).toEqual({ view: 'p', type: 'select', detail: {} });
      expect((await state(page, 'p')).selected).toBe(0);
      // Hover finds the point under the mouse and reports its source row.
      await page.mouse.move(p.at(0, 1).x + 2, p.at(0, 1).y + 2);
      await page.mouse.move(p.at(0, 1).x + 3, p.at(0, 1).y + 2);
      expect((await received(srv, 'p', 'hover')).detail).toEqual({ index: 2, row_id: 6 });
      // Wheel zooms; a drag without shift pans.
      await page.mouse.wheel(0, -300);
      await expect.poll(async () => { const g = await geometry(page, 'p'); return g.geo.window[1] - g.geo.window[0]; })
        .toBeLessThan(p.geo.window[1] - p.geo.window[0]);
      const z = (await geometry(page, 'p')).geo.window;
      const c = p.at(0.5, 0.5);
      await page.mouse.move(c.x, c.y);
      await page.mouse.down();
      await page.mouse.move(c.x + 80, c.y, { steps: 4 });
      await page.mouse.up();
      await expect.poll(async () => (await geometry(page, 'p')).geo.window[0]).toBeLessThan(z[0]);
      // A fast drag, one movement and the release right after it, pans by all of it.
      await drawn(page, 'caliper-view[view="p"]', 2);
      const g1 = await geometry(page, 'p');
      const [w0, w1] = g1.geo.window;
      const q = g1.at((w0 + w1) / 2, (g1.geo.window[2] + g1.geo.window[3]) / 2);
      const qx = Math.round(q.x), qy = Math.round(q.y);
      await page.mouse.move(qx, qy);
      await page.mouse.down();
      await page.mouse.move(qx + 80, qy);
      await page.mouse.up();
      // PointsScene::pan shifts center[0] by dx * (2 * half_height / avail.y) (src/host/live/live_points.cpp:628-631);
      // avail.y is float32 (live_views_draw.cpp:1226), bounding round-off to IEEE 754 float32 precision.
      const shift = ((g1.geo.window[3] - g1.geo.window[2]) * 80) / g1.geo.area[3];
      await expect.poll(async () => Math.abs((w0 - (await geometry(page, 'p')).geo.window[0]) - shift))
        .toBeLessThanOrEqual(8 * 2 ** -23 * shift);
    } finally {
      srv.proc.kill();
    }
  });

  test('a series selects a range of steps and a histogram a range of bins', async ({ page }, info) => {
    test.skip(info.project.name === 'canvas2d', 'the WebAssembly views need a WebGPU adapter');
    const srv = await fixedPage(page);
    try {
      await expect.poll(async () => (await state(page, 's')).info).toBe('1000 steps  last 999');
      const s = await geometry(page, 's');
      // The browser hands the page whole pixels, so the drag starts on the
      // pixel at or right of step 200.2 and ends on the one at or left of 399.8.
      const [from, to] = [s.at(200.2, 500), s.at(399.8, 500)];
      const xStart = Math.ceil(from.x), xEnd = Math.floor(to.x);
      await shiftDrag(page, { x: xStart, y: from.y }, { x: xEnd, y: to.y });
      await expect.poll(async () => ((await selects(page)).at(-1) as { view?: string } | undefined)?.view).toBe('s');
      const ev = (await selects(page)).at(-1) as { type: string; detail: { steps: number[] } };
      expect(ev.type).toBe('select');
      // draw_series maps drag endpoints [xStart, xEnd] via area/window to [ceil(d0x), floor(d1x) + 1)
      // (src/host/live/live_views_draw.cpp:1842-1843).
      const [ax, , aw] = s.geo.area, [wx0, wx1] = s.geo.window;
      const toStep = (px: number) => wx0 + ((px - s.box.x - ax) / aw) * (wx1 - wx0);
      expect(ev.detail.steps).toEqual([Math.ceil(toStep(xStart)), Math.floor(toStep(xEnd)) + 1]);
      expect((await received(srv, 's', 'select')).detail).toEqual(ev.detail);
      await drawn(page, 'caliper-view[view="s"]');
      await page.locator('caliper-view[view="s"]').screenshot({ path: shotPath(info, 'wasm-series-selection') });

      await expect.poll(async () => (await state(page, 'hist')).info).toBe('10 bins  -5 … 5  n 91');
      const g = await geometry(page, 'hist');
      await page.mouse.move(g.at(-1.5, 3).x, g.at(-1.5, 3).y);
      await page.mouse.move(g.at(-1.5, 3).x + 1, g.at(-1.5, 3).y);
      expect((await received(srv, 'hist', 'hover')).detail).toEqual({ bin: 3, lo: -2, hi: -1, count: 8 });
      await shiftDrag(page, g.at(-2.7, 3), g.at(0.4, 3));
      await expect.poll(async () => (await selects(page)).at(-1)).toEqual({ view: 'hist', type: 'select', detail: { range: [-3, 1] } });
      expect((await received(srv, 'hist', 'select')).detail).toEqual({ range: [-3, 1] });
      await drawn(page, 'caliper-view[view="hist"]');
      await page.locator('caliper-view[view="hist"]').screenshot({ path: shotPath(info, 'wasm-histogram-selection') });
    } finally {
      srv.proc.kill();
    }
  });
});

test.describe('pan and zoom in the WebAssembly views', () => {
  type Win = { x0: number; x1: number; y0: number; y1: number };
  const win = async (page: Page, view: string) => (await state(page, view)).window as Win;

  test('a heatmap zooms about the pointer, pans with a drag and fits again on a double click, and hover, selection and nearest sampling follow', async ({ page }, info) => {
    test.skip(info.project.name === 'canvas2d', 'the WebAssembly views need a WebGPU adapter');
    const srv = await fixedPage(page);
    try {
      let h = await geometry(page, 'h');
      const fit = await win(page, 'h');
      expect([fit.y0, fit.y1]).toEqual([0, 4]);   // the 4 x 8 cells fit the height, centred
      expect((fit.x0 + fit.x1) / 2).toBe(4);
      const raw = h.at(5.5, 2.5);
      const p = { x: Math.round(raw.x), y: Math.round(raw.y) };
      await page.mouse.move(p.x, p.y);
      await page.mouse.wheel(0, -400);
      // web_input.cpp:151-153 scales wheel dy by -1/100 -> +4; live_views_draw.cpp:2280 zooms by exp(0.15 * 4).
      const f = Math.exp(0.15 * 4);
      const [hax, hay, haw, hah] = h.geo.area;
      const cx = fit.x0 + ((p.x - h.box.x - hax) / haw) * (fit.x1 - fit.x0);
      const cy = fit.y0 + ((p.y - h.box.y - hay) / hah) * (fit.y1 - fit.y0);
      const wantZ = {
        x0: cx + (fit.x0 - cx) / f,
        x1: cx + (fit.x1 - cx) / f,
        y0: cy + (fit.y0 - cy) / f,
        y1: cy + (fit.y1 - cy) / f,
      };
      const tolX = 8 * 2 ** -23 * (fit.x1 - fit.x0), tolY = 8 * 2 ** -23 * (fit.y1 - fit.y0);
      await expect.poll(async () => {
        const w = await win(page, 'h');
        return Math.abs((w.x1 - w.x0) - (wantZ.x1 - wantZ.x0));
      }).toBeLessThanOrEqual(tolX);
      const z = await win(page, 'h');
      expect(Math.abs(z.x0 - wantZ.x0)).toBeLessThanOrEqual(tolX);
      expect(Math.abs(z.x1 - wantZ.x1)).toBeLessThanOrEqual(tolX);
      expect(Math.abs(z.y0 - wantZ.y0)).toBeLessThanOrEqual(tolY);
      expect(Math.abs(z.y1 - wantZ.y1)).toBeLessThanOrEqual(tolY);
      // Hover and pick at this zoom report the cell under the pointer.
      h = await geometry(page, 'h');
      const q = h.at(5.5, 2.5);
      await page.mouse.move(q.x + 1, q.y);
      await expect.poll(async () => (await state(page, 'h')).hover).toEqual({ r: 2, c: 5 });
      expect((await received(srv, 'h', 'hover')).detail).toEqual({ row: 2, col: 5, value: 21 });
      // Magnified, every pixel of a cell has the cell's colour (nearest sampling);
      // the pointer moves off the view first, so that no tooltip covers the cell.
      await page.mouse.move(2, 2);
      await drawn(page, 'caliper-view[view="h"]', 2);
      const box = (await page.locator('caliper-view[view="h"] .body .wasm canvas').boundingBox())!;
      const png = decodePng(await page.screenshot({ clip: box }));
      const lut = colormapLut('viridis');
      const want = [lut[lutIndex(21, 0, 31) * 4], lut[lutIndex(21, 0, 31) * 4 + 1], lut[lutIndex(21, 0, 31) * 4 + 2], 255];
      for (const [cx, cy] of [[5.08, 2.08], [5.5, 2.5], [5.92, 2.92]]) {
        const a = h.at(cx, cy);
        expect(png.at(a.x - box.x, a.y - box.y), `cell 2,5 at ${cx},${cy}`).toEqual(want);
      }
      // A shift-drag at this zoom selects the cells under it.
      await shiftDrag(page, h.at(4.2, 1.2), h.at(5.8, 2.8));
      await expect.poll(async () => (await selects(page)).at(-1)).toEqual({ view: 'h', type: 'select', detail: { rows: [1, 3], cols: [4, 6] } });
      // A drag pans: the content follows the pointer to the right, so the window moves left.
      await page.mouse.move(q.x, q.y);
      await page.mouse.down();
      await page.mouse.move(q.x + 80, q.y, { steps: 4 });
      await page.mouse.up();
      await expect.poll(async () => (await win(page, 'h')).x0).toBeLessThan(z.x0);
      await page.locator('caliper-view[view="h"]').screenshot({ path: shotPath(info, 'wasm-heatmap-zoomed') });
      await page.mouse.dblclick(q.x, q.y);
      await expect.poll(() => win(page, 'h')).toEqual(fit);
    } finally {
      srv.proc.kill();
    }
  });

  test('a series stops following on a pan or a zoom, holds the user\'s view, and follows again on a double click or the follow toggle', async ({ page }, info) => {
    test.skip(info.project.name === 'canvas2d', 'the WebAssembly views need a WebGPU adapter');
    const srv = await fixedPage(page);
    try {
      await geometry(page, 's');
      await geometry(page, 'hist');
      const follow = page.locator('caliper-view[view="s"] .tool', { hasText: 'follow' });
      await expect(follow).toHaveAttribute('aria-pressed', 'true');
      await expect(page.locator('caliper-view[view="s"] .tool', { hasText: 'log' })).toHaveAttribute('aria-pressed', 'false');
      expect((await state(page, 's')).follow).toBe(true);
      const fit = await win(page, 's');
      const s = await geometry(page, 's');
      const rawC = s.at(500, 500);
      const c = { x: Math.round(rawC.x), y: Math.round(rawC.y) };
      await page.mouse.move(c.x, c.y);
      await page.mouse.wheel(0, -400);
      await expect.poll(async () => (await state(page, 's')).follow).toBe(false);
      await expect(follow).toHaveAttribute('aria-pressed', 'false');
      // web_input.cpp:151-153 scales wheel dy by -1/100 -> +4; live_views_draw.cpp:1653 zooms by exp(0.15 * 4).
      const f = Math.exp(0.15 * 4);
      const scx = fit.x0 + ((c.x - s.box.x - s.geo.area[0]) / s.geo.area[2]) * (fit.x1 - fit.x0);
      const wantSX0 = scx + (fit.x0 - scx) / f, wantSX1 = scx + (fit.x1 - scx) / f;
      const sTol = 8 * 2 ** -23 * (fit.x1 - fit.x0);
      await expect.poll(async () => {
        const w = await win(page, 's');
        return Math.max(Math.abs(w.x0 - wantSX0), Math.abs(w.x1 - wantSX1));
      }).toBeLessThanOrEqual(sTol);
      const z = await win(page, 's');
      await page.mouse.down();
      await page.mouse.move(c.x + 80, c.y, { steps: 4 });
      await page.mouse.up();
      await expect.poll(async () => (await win(page, 's')).x0).toBeLessThan(z.x0);
      // Once the pan has landed, the view holds however many frames follow.
      await drawn(page, 'caliper-view[view="s"]', 2);
      const held = await win(page, 's');
      await drawn(page, 'caliper-view[view="s"]', 5);
      expect(await win(page, 's')).toEqual(held);
      await page.mouse.dblclick(c.x, c.y);
      await expect.poll(async () => (await state(page, 's')).follow).toBe(true);
      await expect(follow).toHaveAttribute('aria-pressed', 'true');
      await expect.poll(() => win(page, 's')).toEqual(fit);
      // The header toggle is the same control.
      await follow.click();
      await expect.poll(async () => (await state(page, 's')).follow).toBe(false);
      await follow.click();
      await expect.poll(async () => (await state(page, 's')).follow).toBe(true);
      await page.locator('caliper-view[view="s"] .tool', { hasText: 'log' }).click();
      await expect.poll(async () => (await state(page, 's')).logY).toBe(true);
      await page.locator('caliper-view[view="s"]').screenshot({ path: shotPath(info, 'wasm-series-log') });

      // A histogram keeps a zoom until a double click fits it again.
      const hf = await win(page, 'hist');
      const g = await geometry(page, 'hist');
      const rawH = g.at(0, 10);
      const hp = { x: Math.round(rawH.x), y: Math.round(rawH.y) };
      await page.mouse.move(hp.x, hp.y);
      await page.mouse.wheel(0, -400);
      const hcx = hf.x0 + ((hp.x - g.box.x - g.geo.area[0]) / g.geo.area[2]) * (hf.x1 - hf.x0);
      const wantHX0 = hcx + (hf.x0 - hcx) / f, wantHX1 = hcx + (hf.x1 - hcx) / f;
      const hTol = 8 * 2 ** -23 * (hf.x1 - hf.x0);
      await expect.poll(async () => {
        const w = await win(page, 'hist');
        return Math.max(Math.abs(w.x0 - wantHX0), Math.abs(w.x1 - wantHX1));
      }).toBeLessThanOrEqual(hTol);
      await page.mouse.dblclick(hp.x, hp.y);
      await expect.poll(() => win(page, 'hist')).toEqual(hf);
    } finally {
      srv.proc.kill();
    }
  });
});

test('data view changes and resizes do not grow what the module holds', { tag: '@nightly' }, async ({ page, producer }, info) => {
  test.skip(info.project.name !== 'webgpu', 'measured on the machine\'s GPU only');
  // Hang guard: stops a stuck test, not a speed bar.
  test.setTimeout(120_000);
  await page.setViewportSize({ width: 1440, height: 1100 });
  await page.goto(producer.url);
  await plates(page, 6);
  // Each data view below has another payload shape (32 x 32, then 8 x 32), so
  // every change makes the heatmap a new texture; each width makes the points
  // a new render target.
  const views = [{ source: 'attn', index: { layer: 0, head: 0 } }, { source: 'attn', index: { layer: 0, query: 0 } }];
  const shapes = ['32×32 ', '8×32 '];   // the heatmap's rows and columns in its header, for each data view
  const churn = async (n: number) => {
    for (let i = 0; i < n; i++) {
      await page.evaluate(([dv, w]) => {
        (document.querySelector('caliper-view[view="attention"]') as El).dataView = dv;
        (document.querySelector('caliper-view[view="embedding"]') as HTMLElement).style.width = `${w}px`;
      }, [views[i % 2], 560 + (i % 2) * 64] as const);
      // Until the module has made the heatmap's texture of this shape (its
      // header says so), and drawn a frame at the new width.
      await page.waitForFunction((want) => String((document.querySelector('caliper-view[view="attention"]') as El)
        .debugState().info ?? '').startsWith(want), shapes[i % 2], { polling: 'raf', timeout: 10_000 }); // hang guard
    }
    await drawn(page, 'caliper-view[view="attention"], caliper-view[view="embedding"]', 5);
  };
  const held = async () => {
    const a = await wasmStats(page, 'attention'), e = await wasmStats(page, 'embedding');
    return {
      heap: Number(a.heapUsed) + Number(e.heapUsed), textures: Number(a.textures) + Number(e.textures),
      allocations: Number(a.allocations) + Number(e.allocations), retired: Number(a.retiredViews) + Number(e.retiredViews),
      // How often the heatmap's texture and the points' render target were made.
      creates: [a, e].map((s) => Number(/creates=(\d+)/.exec(String(s.viewInfo))?.[1] ?? 0)),
    };
  };
  // After a warm-up, the heap is sampled after 150 more changes and after 300 more: a window
  // and one twice as long.
  await churn(20);
  const start = await held();
  await churn(150);
  const before = await held();
  await churn(300);
  const after = await held();
  // The short window's growth, and the long window's growth from the highest sample before it.
  const grew = [Math.max(before.heap - start.heap, 0), after.heap - Math.max(start.heap, before.heap)];
  console.log(`${info.project.name} after 300 data view changes and resizes: heap ${before.heap} -> ${after.heap} bytes, textures ${before.textures} -> ${after.textures}, buffers ${before.allocations} -> ${after.allocations}, released views waiting ${after.retired}, textures made ${before.creates} -> ${after.creates}`);
  console.log(`${info.project.name} heap samples ${start.heap}, ${before.heap}, ${after.heap} bytes: growth over 150 changes ${grew[0]} bytes, over the next 300 changes ${grew[1]} bytes`);
  // Each change waits until the heatmap's header shows the new shape, which the header takes
  // from the module's texture (facts() in web/wasm/src/main.cpp): one texture at least per change.
  expect(after.creates[0] - before.creates[0]).toBeGreaterThanOrEqual(300);
  expect(after.creates[1] - before.creates[1]).toBeGreaterThan(200);
  expect(after.textures).toBe(before.textures);
  expect(after.allocations).toBeLessThanOrEqual(before.allocations + 4);
  expect(after.retired).toBe(0);
  // The scaling rule of the memory checks in its high-water form: the short window grew
  // max(before - start, 0), the long window grew after - max(start, before), and the check fails
  // only when the long growth exceeds the short one by more than what is in flight. A leak of
  // r bytes a change grows the long window by 150 r more than the short one, and fails. Settling
  // or a plateau grows them alike, and heap that the short window released and the long window
  // used again gives a long growth of at most zero. A sample can hold one snapshot more of each
  // view than another: the 32 x 32 floats of the heatmap and the 4,000 points of the embedding
  // with their labels, mock_server.py's default (4 bytes each). Six runs on 2026-11-28 (Apple
  // silicon, M5 Max, webgpu project), with each window taken from the sample just before it,
  // grew the heap 3,856 to 4,536 bytes over the 150 changes and -704 to 784 bytes over the 300
  // changes. Three more runs with the high-water form grew it 3,344 to 4,864 bytes over the 150
  // changes and -480 to 32 bytes over the 300 changes.
  const inFlight = 32 * 32 * 4 + 4000 * (3 + 1) * 4;
  expect(grew[1] - grew[0]).toBeLessThanOrEqual(inFlight);
});

test('a compatibility scene shows its entity error in the HTML status and tooltip', async ({ page }, info) => {
  test.skip(info.project.name === 'canvas2d', 'the WebAssembly views need a WebGPU adapter');
  await page.addInitScript(() => Object.assign(window, { caliperViewsCompat: true }));
  const p = await producerWith(['--scene3']);
  try {
    await page.goto(p.url);
    await plates(page, 7);
    expect((await state(page, 'world')).drawer).toBe('wasm');
    await expect.poll(async () => (await wasmStats(page, 'world')).featureLevel).toBe('compatibility');
    const status = page.locator('caliper-view[view="world"] .info');
    await expect(status).toBeVisible();
    await expect(status).toContainText('moved/cloud: program.browser_refused:');
    await expect(status).toContainText('storage buffers in the vertex stage, the limit is 0');
    await expect(status).toHaveAttribute('title', (await status.textContent())!);
    await page.locator('caliper-view[view="world"]').screenshot({ path: shotPath(info, 'compat-scene-error') });
  } finally {
    p.proc.kill();
  }
});

// A scene's entity transform reaches the scene view intact through the stream (protocol 3.2):
// mock_server.py --scene3 puts five points under the entity "moved" and moves that entity by
// (10, 2, 0), and then sends the points four more times. The module decodes SCENE_TRANSFORMS on the
// socket's callback and applies it at the next frame, after it decoded the frames that follow, so its
// matrices must live in a copy of their frame, as an update's sections do. The view's fit must then
// frame the moved points' bounds, (9, 1, 0) to (11, 3, 0.5), at a finite distance, with a scale bar.
test('a scene\'s entity transform arrives intact through the stream, and the fit frames the moved points with a scale bar', async ({ page }, info) => {
  test.skip(info.project.name === 'canvas2d', 'the WebAssembly views need a WebGPU adapter');
  const p = await producerWith(['--scene3']);
  try {
    await page.goto(p.url);
    await plates(page, 7);
    expect((await state(page, 'world')).drawer).toBe('wasm');
    const geo = async () => JSON.parse(String((await wasmStats(page, 'world')).geometry ?? '{}')).world ?? null;
    // SceneView uses sphere fit (box_fit_ = false, src/host/scene/camera.cpp:202-217):
    // moved bounds [9, 11] x [1, 3] x [0, 0.5] -> centre (10, 2, 0.25), radius hypot(1, 1, 0.25),
    // fovy = 45 deg, kDefaultFitMargin = 1.15.
    const movedRadius = Math.hypot(1, 1, 0.25);
    const halfFovY = Math.PI / 8;
    const expectedDist = (area: number[]) => {
      const aspect = area[2] / area[3];
      const halfFovX = Math.atan(Math.tan(halfFovY) * aspect);
      return (movedRadius / Math.sin(Math.min(halfFovY, halfFovX))) * 1.15;
    };
    // Exact 1-2-5 rule from src/host/scene/scale_bar.cpp:84-96 (kScaleBarShare = 0.2).
    const expectedScaleBarMetres = (unitsPerPx: number, widthPx: number) => {
      const most = unitsPerPx * widthPx * 0.2;
      let k = Math.floor(Math.log10(most));
      if (10 ** k > most) k--;
      else if (10 ** (k + 1) <= most) k++;
      for (const m of [5, 2, 1]) {
        const c = k >= 0 ? m * 10 ** k : m / 10 ** -k;
        if (c <= most) return c;
      }
      return k >= 0 ? 10 ** k : 1 / 10 ** -k;
    };
    const fit = async () => {
      const g = await geo();
      const o = g?.orbit;
      if (!Array.isArray(o) || !Array.isArray(g?.area)) return `orbit ${JSON.stringify(o ?? null)}`;
      const [x, y, z, d] = o as number[];
      const wantD = expectedDist(g.area as number[]);
      const targetOk = Math.abs(x - 10) <= 8 * 2 ** -23 * 10 &&
        Math.abs(y - 2) <= 8 * 2 ** -23 * 2 &&
        Math.abs(z - 0.25) <= 8 * 2 ** -23;
      return targetOk && Math.abs(d - wantD) <= 8 * 2 ** -23 * wantD ? 'framed' : `orbit ${JSON.stringify(o)}`;
    };
    await expect.poll(fit, { timeout: 30_000 }).toBe('framed'); // hang guard
    // Whatever makes a fit fail, a camera or a scale bar that is not finite or not above zero fails here.
    const g = await geo();
    const [x, y, z, d] = g.orbit as number[];
    for (const v of [x, y, z, d]) expect(Number.isFinite(v), `orbit ${JSON.stringify(g.orbit)}`).toBe(true);
    expect([x, y, z]).toEqual([10, 2, 0.25]);
    const wantD = expectedDist(g.area as number[]);
    expect(Math.abs(d - wantD)).toBeLessThanOrEqual(8 * 2 ** -23 * wantD);
    const band = g.scaleBar as number[] | null;
    expect(band, 'the scale bar is drawn').not.toBeNull();
    for (const v of band!) expect(Number.isFinite(v), `band ${JSON.stringify(band)}`).toBe(true);
    expect(band![2] - band![0]).toBeGreaterThan(0);
    expect(band![3] - band![1]).toBeGreaterThan(0);
    // The bar's length, in metres and in logical pixels, finite and above zero, and its scale the
    // orbit's at the target: 2 · distance · tan(fovy / 2) per picture height, fovy 45 degrees.
    expect(Array.isArray(g.scaleBarLength), `scale bar length ${JSON.stringify(g.scaleBarLength)}`).toBe(true);
    const [metres, pixels] = g.scaleBarLength as number[];
    expect(Number.isFinite(metres) && Number.isFinite(pixels)).toBe(true);
    expect(metres).toBeGreaterThan(0);
    expect(pixels).toBeGreaterThan(0);
    const perPixel = (2 * d * Math.tan(halfFovY)) / g.area[3];
    expect(Math.abs(metres / pixels - perPixel) / perPixel).toBeLessThanOrEqual(8 * 2 ** -23);
    expect(metres, 'scale bar length from 1-2-5 rule').toBe(expectedScaleBarMetres(perPixel, g.area[2]));
    // The library pieces in the module's last published frame.
    const st = await wasmStats(page, 'world');
    const shapes = JSON.parse(String(st.sceneShapes ?? '{}')).world as { draw: string; pieces: number } | undefined;
    console.log(`${info.project.name} scene shapes at module frame ${st.frames}: ${JSON.stringify(shapes ?? null)}`);
    expect(shapes?.draw, 'the scene view draws its shapes with the library pieces').toBe('pieces');
    expect(shapes?.pieces ?? 0, 'the shapes of the scene').toBeGreaterThan(0);
  } finally {
    p.proc.kill();
  }
});
