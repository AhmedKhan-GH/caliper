// The pixel comparison of a whole dashboard between the app and the browser's blueprint page: the
// MNIST probe dashboard as a short seeded run left it, recorded once into tests/draw_parity/dashboard
// (the saved blueprint and the panel.data answer of every leaf, as the app gave them to a viewer). The
// app's side, tests/draw_parity/dashboard_parity_app.cpp (ctest caliper_draw_parity_dashboard_app),
// draws the recording with the app's blueprint runtime on Metal at 1280 by 750; here the blueprint page draws
// the same answers, served by the mock of the app, in a window of 1280 by 800, whose area under the
// page's bar is 1280 by 750. Nothing trains: both sides draw the recorded lines and the recorded
// resource versions of the two programs.
//
// The picture is tied to a frame: once every program of the module reports that it draws the
// recorded step, each module canvas is copied in the same task as a module frame that its programs
// drew with the app's counts of draws and instances (a WebGPU canvas keeps its texture only until
// the end of that task, and the rule of a copy is in the init script below). A callback that runs
// after every other animation callback of one frame then puts the page's canvas and the copies into
// one picture. The test then checks the counts of each program at the publish of its copy against
// the app's report.json: the same draws and the same instances, exactly.
//
// The rules, as tests/draw_parity uses them, without ID targets, so a pixel's neighborhood tells
// its kind, applied to each panel, control and tab strip on its own (the app's rectangles), and to
// the rest of the area. Two colors are the same under the one color rule of color.ts: a CIELAB
// difference ΔE*ab of at most 2.3 (its source is in color.ts) and the same alpha.
//   - an interior pixel, whose 3 by 3 neighborhood is one color in both pictures, has the same
//     color in both, everywhere;
//   - an edge pixel may differ. The edge pixels that differ and take neither side (their color is
//     not the color of a pixel of the other picture's neighborhood) are counted, and their share
//     of each region is printed and recorded (parity-metrics), not gated;
//   - text: the app draws its text with ImGui's rasterizer and the page with the browser's, so the
//     comparison masks the box of every string the page draws (globalThis.caliperTextLog, grown by
//     1 pixel for the Math.round vs IM_TRUNC origin and ascent-ceiling difference between Canvas 2D
//     and ImGui) in both pictures, and checks the strings and their places on their own: the
//     layout's rectangles of every panel and control are the app's to the pixel, the tab labels are
//     the app's, and each panel's title is drawn by the page at the app's place exactly, as the
//     same rule computes it on both sides. The legend's names and the toggle's text are drawn. The
//     labels that the programs' text tables give are drawn by the same ImGui code in both, over each
//     scene; each side reports their strings and boxes (the app's report.json, the module's stats),
//     the test checks the same strings in the same boxes and each scene on the app's rectangle,
//     exactly, and masks those exact boxes in both pictures.
//
// The picture of each side and their difference are saved as parity-dashboard.png under the shots
// folder and CALIPER_DRAW_PARITY_CAPTURES, and the test's figures as parity-metrics-dashboard-<project>.json
// in the same folders (recordParityMetrics in util.ts). Where the app's side had no Metal device
// (dashboard_out/skipped.txt) or did not run, the page still draws the recording and checks its own
// picture, taken from a frame whose programs drew above 0 draws, because no app count exists to
// equal. The test is then reported as skipped with that reason, as it is without the recording or
// the WebAssembly views, and it fails with CALIPER_REQUIRE_PARITY_APP=1, as in CI. The canvas2d
// project has no WebGPU, so the programs cannot draw there, and it is skipped.

import { test, expect, type Page } from '@playwright/test';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { mockApp, openBlueprint, VIEWS_FILES, type Json, type MockApp } from './blueprint-mock.js';
import { appSideMissing, recordParityMetrics, REPO, shotPath } from './util.js';
import { ColorStats, DELTA_E_JND, pixelDeltaE, sameColor } from './color.js';

const WASM = process.env.CALIPER_WASM_DIR ?? path.join(REPO, 'python', 'caliper', '_web');
const FIXTURE = path.join(REPO, 'tests', 'draw_parity', 'dashboard');
const APP = process.env.CALIPER_DASHBOARD_PARITY_DIR ?? path.join(REPO, 'cmake-build-release', 'tests', 'draw_parity', 'dashboard_out');
const CAPTURES = process.env.CALIPER_DRAW_PARITY_CAPTURES ?? '';
const W = 1280, H = 750;
// The share of a region's edge pixels that differ and take neither side is reported, not gated. In a plot panel it is
// the largest: its lines come from two rasterizers, ImPlot's anti-aliased polylines (triangle strips with a feathered
// fringe) in the app and Canvas 2D strokes in the page, whose coverage of a 1.25 px line differs along every line, so
// most pixels of every line are edge pixels that take neither side. The frame, the grid, the ticks, the legend and the
// layout keep the color rule of every region's interior, and the names, places and legend entries are checked as
// strings.

/** The figures of the test that ran last, recorded after it, also when it failed. */
let metrics: Record<string, unknown> | null = null;
test.afterEach(async ({}, info) => {
  if (metrics) await recordParityMetrics(info, 'dashboard', metrics);
  metrics = null;
});

test.beforeEach(({}, info) => {
  test.skip(info.project.name === 'canvas2d', 'the programs draw with WebGPU, which the canvas2d project disables');
  if (!VIEWS_FILES.every((f) => fs.existsSync(path.join(WASM, f)))) appSideMissing(info, `needs the WebAssembly views in ${WASM}`);
  if (!fs.existsSync(path.join(FIXTURE, 'blueprint.json'))) appSideMissing(info, 'needs the recording in tests/draw_parity/dashboard');
});

function encodePng(width: number, height: number, rgba: Uint8Array): Buffer {
  const table = Array.from({ length: 256 }, (_, n) => {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    return c >>> 0;
  });
  const crc = (b: Buffer) => {
    let c = 0xffffffff;
    for (const x of b) c = table[(c ^ x) & 0xff] ^ (c >>> 8);
    return (c ^ 0xffffffff) >>> 0;
  };
  const chunk = (type: string, data: Buffer) => {
    const len = Buffer.alloc(4);
    len.writeUInt32BE(data.length);
    const body = Buffer.concat([Buffer.from(type, 'ascii'), data]);
    const sum = Buffer.alloc(4);
    sum.writeUInt32BE(crc(body));
    return Buffer.concat([len, body, sum]);
  };
  const head = Buffer.alloc(13);
  head.writeUInt32BE(width, 0);
  head.writeUInt32BE(height, 4);
  head[8] = 8;
  head[9] = 6;
  const raw = Buffer.alloc((width * 4 + 1) * height);
  for (let y = 0; y < height; y++) Buffer.from(rgba.buffer, rgba.byteOffset + y * width * 4, width * 4).copy(raw, y * (width * 4 + 1) + 1);
  return Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), chunk('IHDR', head),
    chunk('IDAT', zlib.deflateSync(raw)), chunk('IEND', Buffer.alloc(0))]);
}

interface TextBox { s: string; x: number; y: number; w: number; h: number }
/** A program's entry of a module's stats.programs, as the module publishes it. */
interface ModuleProgram { id: string; state: string; step: number; frames: number; draws: number; instances: number }
interface Composite {
  rgba: string; texts: TextBox[]; state: Json; programs: Json; frame: number; labels: Record<string, TextBox[]>; scenes: Record<string, number[]>;
  /** Each module's stats.programs at the publish whose picture the capture took. */
  accepted: Record<string, ModuleProgram[]>;
}
/**
 * The app's draw of each program (report.json, programs[].draw): its state, the step of its resources, and the
 * draw records of its last encoded frame (`draws`) with the sum of their instance counts (`instances`).
 */
type AppDraws = Record<string, { state: string; step: number; draws: number; instances: number }>;

const INSTRUMENT_ID = 'mnist_parity';

/** The recording as the mock app's instruments and answers. */
function recording(): { app: MockApp; blueprint: Json; step: number } {
  const blueprint = JSON.parse(fs.readFileSync(path.join(FIXTURE, 'blueprint.json'), 'utf8')) as Json;
  const data: Record<string, Json> = {};
  let step = -1;
  for (const f of fs.readdirSync(path.join(FIXTURE, 'panels'))) {
    if (!f.endsWith('.json')) continue;
    const a = JSON.parse(fs.readFileSync(path.join(FIXTURE, 'panels', f), 'utf8')) as Json;
    for (const p of a.data?.programs ?? []) for (const r of p.resources ?? []) step = Math.max(step, r.step);
    data[f.slice(0, -5)] = a;
  }
  return { app: { blueprints: { [INSTRUMENT_ID]: blueprint }, data: { [INSTRUMENT_ID]: data }, requests: [] }, blueprint, step };
}

/** The hang guard of each wait of the capture: for every program to run, then for the frames that it drew. */
const WAIT_MS = 90_000;

/**
 * The error of a wait that timed out: each module program's state, step, frames, draws and instances as the module
 * reports them, beside the app's (none without an app side), why the capture did not take each module's frame, then
 * the page's state, each module's counters and the console.
 */
async function waitFailed(page: Page, e: unknown, consoleLines: string[], app: AppDraws | null): Promise<Error> {
  const why = await page.evaluate((app) => {
    const w = window as any, s = w.caliperBlueprint?.debugState(), d = w.__dashboard;
    const mounts = w.caliperBlueprint ? [...(w.caliperBlueprint.programs.mounts as Map<string, any>).values()] : [];
    const programs: string[] = [];
    for (const m of mounts) {
      const raw = m.handle?.stats.programs;
      let list: any[] = [];
      try { list = typeof raw === 'string' ? JSON.parse(raw) : Array.isArray(raw) ? raw : []; } catch { /* not yet published */ }
      for (const p of list) {
        const a = app?.[p.id];
        programs.push(`${m.panel}/${p.id}: ${p.state}, step ${p.step}, frames ${p.frames}; ` + (a
          ? `draws ${p.draws} in the browser, ${a.draws} in the app; instances ${p.instances} in the browser, ${a.instances} in the app; ` +
            `the app's program ${a.state} at step ${a.step}`
          : `draws ${p.draws}, instances ${p.instances} (no app side)`));
      }
      if (d?.armed) programs.push(`${m.panel}: ${d.snaps.has(m.panel) ? 'taken' : `not taken (${d.why.get(m.panel) ?? 'no publish of the module since the capture was armed'})`}`);
    }
    const mods = mounts.map((m) => ({ panel: m.panel, failed: m.failed, starting: !!m.starting, stats: m.handle?.stats ?? null }));
    return { programs, state: { panels: s?.panels.map((p: any) => [p.id, p.drawn, p.state]), programs: s?.programs, mods } };
  }, app).catch(() => ({ programs: [] as string[], state: {} }));
  return new Error(`${e}: ${why.programs.join('; ')}; ${JSON.stringify(why.state).slice(0, 4000)}; ` +
    `console: ${consoleLines.slice(-30).join(' | ').slice(0, 3000)}`);
}

/**
 * The page's picture at the first frame at which every program draws `step` with the app's counts (`app`, or draws
 * above 0 without an app side), with the text it drew.
 */
async function composite(page: Page, step: number, programs: number, consoleLines: string[], app: AppDraws | null): Promise<Composite> {
  await page.waitForFunction(([step, n]) => {
    const s = (window as any).caliperBlueprint?.debugState();
    if (!s || !s.panels.length || !s.panels.every((p: any) => p.drawn || p.primitive === 'scene')) return false;
    const progs = Object.values(s.programs).flatMap((m: any) => m.programs);
    const mods = (window as any).caliperBlueprint.programs;
    let running = 0;
    for (const m of (mods.mounts as Map<string, any>).values()) {
      const list = m.handle?.stats.programs;
      // Drawing the recorded step; slow software adapters warn on frame time and keep running.
      for (const p of (typeof list === 'string' ? JSON.parse(list) : list ?? []) as any[])
        if (p.state === 'running' && p.step === step && p.frames >= 1) running++;
    }
    return progs.length === n && running === n && s.controls.every((c: any) => c.text || c.kind === 'readout');
  }, [step, programs], { timeout: WAIT_MS, polling: 100 }).catch(async (e) => { throw await waitFailed(page, e, consoleLines, app); });
  await page.evaluate(({ step, app }) => {
    const w = window as any;
    w.caliperBlueprint.stop();
    w.__dashboard.step = step;
    w.__dashboard.app = app;
    w.__dashboard.result = null;
    w.__dashboard.snaps.clear();
    w.__dashboard.accepted.clear();
    w.__dashboard.ready = () => {
      for (const m of (w.caliperBlueprint.programs.mounts as Map<string, any>).values()) {
        const mc = m.handle?.canvas as HTMLCanvasElement | undefined;
        if (!mc || m.box.style.display === 'none') continue;
        if (!w.__dashboard.snaps.has(m.panel)) return false;
      }
      return w.caliperTextLog.length > 0;
    };
    w.__dashboard.compose = () => {
      const area = document.getElementById('area')!.getBoundingClientRect();
      const d = window.devicePixelRatio || 1;
      const c = document.createElement('canvas');
      c.width = Math.round(area.width * d);
      c.height = Math.round(area.height * d);
      const g = c.getContext('2d', { willReadFrequently: true })!;
      g.drawImage(document.getElementById('canvas') as HTMLCanvasElement, 0, 0);
      for (const m of (w.caliperBlueprint.programs.mounts as Map<string, any>).values()) {
        const mc = m.handle?.canvas as HTMLCanvasElement | undefined;
        if (!mc || m.box.style.display === 'none') continue;
        const snap = w.__dashboard.snaps.get(m.panel) as HTMLCanvasElement | undefined;
        const r = mc.getBoundingClientRect();
        g.drawImage(snap ?? mc, Math.round((r.left - area.left) * d), Math.round((r.top - area.top) * d), Math.round(r.width * d), Math.round(r.height * d));
      }
      const px = g.getImageData(0, 0, c.width, c.height).data;
      let bin = '';
      for (let i = 0; i < px.length; i += 0x8000) bin += String.fromCharCode(...px.subarray(i, i + 0x8000));
      return btoa(bin);
    };
    // The labels that each module drew over its scene (its stats, CSS pixels of its canvas), in the area's pixels,
    // and where each module's canvas lies.
    const modules = () => {
      const area = document.getElementById('area')!.getBoundingClientRect();
      const labels: Record<string, { s: string; x: number; y: number; w: number; h: number }[]> = {};
      const scenes: Record<string, number[]> = {};
      for (const m of (w.caliperBlueprint.programs.mounts as Map<string, any>).values()) {
        const mc = m.handle?.canvas as HTMLCanvasElement | undefined;
        if (!mc || m.box.style.display === 'none') continue;
        const r = mc.getBoundingClientRect(), x = r.left - area.left, y = r.top - area.top;
        scenes[m.panel] = [x, y, r.width, r.height];
        let list: [string, number, number, number, number][] = [];
        try { list = JSON.parse(String(m.handle.stats.pageLabels ?? '[]')); } catch { /* not yet published */ }
        labels[m.panel] = list.map(([s, x0, y0, x1, y1]) => ({ s, x: x + x0, y: y + y0, w: x1 - x0, h: y1 - y0 }));
      }
      return { labels, scenes };
    };
    w.__dashboard.done = (rgba: string, frame: number) => { w.__dashboard.result = { rgba, frame, texts: [...w.caliperTextLog],
      state: w.caliperBlueprint.debugState(), programs: w.caliperBlueprint.programs.debug(), ...modules(),
      accepted: Object.fromEntries(w.__dashboard.accepted) }; };
    // The page draws once more, so the text log holds this picture's text.
    w.caliperTextLog.length = 0;
    w.caliperBlueprint.redraw();
    requestAnimationFrame(() => w.__dashboard.arm());
  }, { step, app });
  await page.waitForFunction(() => (window as any).__dashboard.result !== null, null, { timeout: WAIT_MS, polling: 100 })
    .catch(async (e) => { throw await waitFailed(page, e, consoleLines, app); });
  return page.evaluate(() => (window as any).__dashboard.result as Composite);
}

interface Counts { area: number; interior: number; edge: number; edgeDiffer: number; masked: number; color: ColorStats }
interface Comparison extends Counts { differShare: number; diff: Uint8Array; regions: Counts[] }

const counts = (): Counts => ({ area: 0, interior: 0, edge: 0, edgeDiffer: 0, masked: 0, color: new ColorStats() });

/** Compares the pictures, counting each pixel in the whole and in its region (region[p], an index into `names`). */
function compare(app: Uint8Array, web: Uint8Array, mask: Uint8Array, region: Uint8Array, names: string[]): Comparison {
  const c: Comparison = { ...counts(), differShare: 0, diff: new Uint8Array(W * H * 4), regions: names.map(counts) };
  // One color in the 3 by 3 neighborhood: each neighbor has the color of the pixel under the color rule.
  const flat = (a: Uint8Array, x: number, y: number) => {
    const p = 4 * (y * W + x);
    for (let dy = -1; dy <= 1; dy++)
      for (let dx = -1; dx <= 1; dx++) {
        const nx = x + dx, ny = y + dy;
        if (nx < 0 || ny < 0 || nx >= W || ny >= H) continue;
        if (!sameColor(a, p, a, 4 * (ny * W + nx))) return false;
      }
    return true;
  };
  // Whether the color of `a` at (x, y) is the color of a pixel of `b` in its 3 by 3 neighborhood, under the rule.
  const tookSide = (a: Uint8Array, b: Uint8Array, x: number, y: number) => {
    const p = 4 * (y * W + x);
    for (let dy = -1; dy <= 1; dy++)
      for (let dx = -1; dx <= 1; dx++) {
        const nx = x + dx, ny = y + dy;
        if (nx < 0 || ny < 0 || nx >= W || ny >= H) continue;
        if (sameColor(a, p, b, 4 * (ny * W + nx))) return true;
      }
    return false;
  };
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const p = y * W + x, o = 4 * p, r = c.regions[region[p]];
      c.diff[o + 3] = 255;
      c.area++;
      r.area++;
      if (mask[p]) {
        c.masked++;
        r.masked++;
        c.diff[o + 2] = 90;   // text, masked: dark blue
        continue;
      }
      const e = pixelDeltaE(app, o, web, o);
      const same = e <= DELTA_E_JND && app[o + 3] === web[o + 3];
      if (!(flat(app, x, y) && flat(web, x, y))) {
        c.edge++;
        r.edge++;
        const differs = !same && !(tookSide(web, app, x, y) || tookSide(app, web, x, y));
        if (differs) {
          c.edgeDiffer++;
          r.edgeDiffer++;
          c.diff[o] = 255;
          c.diff[o + 1] = 220;
        } else c.diff[o] = c.diff[o + 1] = c.diff[o + 2] = same ? 40 : 110;
        continue;
      }
      c.interior++;
      r.interior++;
      c.color.add(app, web, o, x, y, e);
      r.color.add(app, web, o, x, y, e);
      if (!same) c.diff[o] = 255;
      else c.diff[o] = c.diff[o + 1] = c.diff[o + 2] = Math.min(255, Math.round(e * 40));
    }
  c.differShare = c.edgeDiffer / (W * H);
  return c;
}

test('the MNIST dashboard draws in the browser as in the app, on the same recorded data', async ({ page }, info) => {
  test.setTimeout(240_000);
  const { app, blueprint, step } = recording();
  metrics = {};
  const nPrograms = (blueprint.program ?? []).length;
  expect(step, 'the recording holds resource versions').toBeGreaterThan(0);
  await page.addInitScript(() => {
    const w = window as any;
    w.caliperTextLog = [];
    w.__dashboard = { armed: false, compose: null, done: null, ready: null, result: null, step: -1, snaps: new Map(),
      seen: new Map(), why: new Map(), accepted: new Map(), app: null, arm: null };
    // Each module's WebGPU canvas keeps its presented surface texture only within the animation
    // frame that rendered it, and a slow software adapter can skip or delay a swapchain texture on
    // one tick; copy each presented canvas synchronously after its callback and finish once all
    // shown modules have presented a frame that their programs drew.
    //
    // The rule of a copy: it counts only when the programs drew that frame as the app drew theirs.
    // A frame of the cleared ground alone is opaque too, so the copy is judged by the module's
    // counters. The module publishes them (Module.caliperStats: `frames`, its own frames, and
    // `programs`, each program's state, step, `frames`, the frames that the program encoded, and
    // `draws` and `instances`, the draw records that the program's last call of
    // DrawRuntime::encode issued and the sum of their instance counts, both 0 when that call
    // returned early) at the end of a frame, every 15 frames or 250 ms
    // (web/wasm/src/main.cpp). A program's counters are its runtime's at the publish, because the
    // scene view reports each encoded frame to the module (report_state in
    // src/host/live/live_scene.cpp). The first look after a publish follows that frame's callback
    // in the same task, so the counters there are that frame's. A copy taken there counts when
    // every program of the module runs at the recorded step, its `draws` and `instances` equal the
    // app's for that program (report.json, read before the capture), and its `frames` grew by as
    // many frames as the module drew since the publish before. Both sides run the same
    // caliper_draw::DrawRuntime on the same data, thus the counts are exact, not a bound. Without an
    // app side the counts must be above 0, which is what drawn means; the test then ends through
    // appSideMissing, and the copy feeds only the browser's own picture.
    //
    // Why the equal growth of `frames` stays: `draws` and `instances` describe the program's last
    // call of encode, and the module's last frame need not make that call. While a program is
    // late, the view keeps the picture it holds and calls no program's encode, or, without a
    // picture, draws the other programs alone (SceneView::render). Such a frame grows the module's
    // count and not the program's, while the program's counts still describe its earlier call.
    // With the page's feed, the module renders its one scene view once in each of its frames, and
    // while no program is late the view clears its target and encodes each running program once
    // in each render. Thus equal growth means that each program encoded each of those frames, the
    // last one too, and the counts then say that this encode drew what the app's drew. A frame
    // that encodes no pass grows `frames` too, and its `draws` of 0 now tells it.
    const programsOf = (stats: any): any[] => {
      const raw = stats?.programs;
      try { return typeof raw === 'string' ? JSON.parse(raw) : Array.isArray(raw) ? raw : []; } catch { return []; }
    };
    const framesOf = (list: any[]): Record<string, number> => Object.fromEntries(list.map((p) => [p.id, Number(p.frames)]));
    // The counts when the capture is armed: the first publish after it is compared with them.
    w.__dashboard.arm = () => {
      const d = w.__dashboard;
      for (const m of (w.caliperBlueprint.programs.mounts as Map<string, any>).values()) {
        const stats = m.handle?.stats, frames = framesOf(programsOf(stats));
        d.seen.set(m.panel, { drawn: Number(stats?.frames), frames });
      }
      d.why.clear();
      d.armed = true;
    };
    // Null when the module published nothing since the last look, else the programs of the publish
    // and why its frame does not count ('' when it counts).
    const judge = (m: any): { why: string; list: any[] } | null => {
      const d = w.__dashboard, stats = m.handle?.stats, seen = d.seen.get(m.panel);
      const drawn = Number(stats?.frames);
      if (!seen || !Number.isFinite(drawn) || drawn === seen.drawn) return null;
      const list = programsOf(stats), frames = framesOf(list);
      d.seen.set(m.panel, { drawn, frames });
      const why = (): string => {
        for (const { id } of (m.programs ?? []) as { id: string }[]) {
          const p = list.find((q) => q.id === id), a = d.app?.[id];
          if (!p) return `${id}: the module does not report it`;
          if (p.state !== 'running' || p.step !== d.step) return `${id}: ${p.state} at step ${p.step}`;
          if (d.app && !a) return `${id}: the app's report.json has no such program`;
          if (a && (p.draws !== a.draws || p.instances !== a.instances))
            return `${id}: draws ${p.draws} in the browser, ${a.draws} in the app; instances ${p.instances} in the browser, ${a.instances} in the app`;
          if (!a && !(Number(p.draws) > 0)) return `${id}: draws ${p.draws}, instances ${p.instances}: it drew nothing (no app side)`;
          if (frames[id] - seen.frames[id] !== drawn - seen.drawn)
            return `${id}: drew ${frames[id] - seen.frames[id]} of the module's ${drawn - seen.drawn} frames since its publish before`;
        }
        return '';
      };
      return { why: why(), list };
    };
    const original = window.requestAnimationFrame.bind(window), cancel = window.cancelAnimationFrame.bind(window);
    let last = 0, lastBatch = -1, frame = 0;
    let check: HTMLCanvasElement | null = null;
    let cg: CanvasRenderingContext2D | null = null;
    const snapshotModules = () => {
      const mounts = w.caliperBlueprint?.programs?.mounts as Map<string, any> | undefined;
      if (!mounts) return;
      if (!check) {
        check = document.createElement('canvas');
        check.width = 1;
        check.height = 1;
        cg = check.getContext('2d', { willReadFrequently: true });
      }
      if (!cg) return;
      for (const m of mounts.values()) {
        const mc = m.handle?.canvas as HTMLCanvasElement | undefined;
        if (!mc || m.box.style.display === 'none' || mc.width < 1 || mc.height < 1) continue;
        const judged = judge(m);
        if (judged === null) continue;
        if (judged.why) {
          w.__dashboard.why.set(m.panel, judged.why);
          continue;
        }
        // The canvas holds the texture of its frame only in that frame's task.
        cg.clearRect(0, 0, 1, 1);
        cg.drawImage(mc, 0, 0, 1, 1, 0, 0, 1, 1);
        if (cg.getImageData(0, 0, 1, 1).data[3] !== 255) {
          w.__dashboard.why.set(m.panel, 'the canvas held no texture at the publish');
          continue;
        }
        w.__dashboard.why.delete(m.panel);
        let probe = w.__dashboard.snaps.get(m.panel) as HTMLCanvasElement | undefined;
        if (!probe) probe = document.createElement('canvas');
        if (probe.width !== mc.width || probe.height !== mc.height) {
          probe.width = mc.width;
          probe.height = mc.height;
        }
        const pg = probe.getContext('2d', { willReadFrequently: true })!;
        pg.clearRect(0, 0, probe.width, probe.height);
        pg.drawImage(mc, 0, 0);
        w.__dashboard.snaps.set(m.panel, probe);
        w.__dashboard.accepted.set(m.panel, judged.list);
      }
    };
    const capture = (t: number) => {
      last = 0;
      frame++;
      const d = w.__dashboard;
      if (!d.armed || !d.compose) return;
      snapshotModules();
      if (d.ready && !d.ready()) {
        last = original(capture);
        lastBatch = t;
        return;
      }
      d.armed = false;
      d.done(d.compose(), frame);
    };
    window.requestAnimationFrame = (cb: FrameRequestCallback) => original((t) => {
      cb(t);
      if (!w.__dashboard.armed) return;
      snapshotModules();
      if (last && lastBatch === t) cancel(last);
      else if (last) return;   // registered in an earlier frame: it runs in this one, after this callback
      last = original(capture);
      lastBatch = t;
    });
  });
  // The app's side, read before the capture, whose rule takes the app's counts of each program.
  const skipped = path.join(APP, 'skipped.txt'), report = path.join(APP, 'app', 'report.json');
  const rep = !fs.existsSync(skipped) && fs.existsSync(report) ? JSON.parse(fs.readFileSync(report, 'utf8')) as Json : null;
  let appDraws: AppDraws | null = null;
  if (rep) {
    expect((rep.programs as Json[]).map((p) => p.id).sort(), 'the programs of the app\'s report.json')
      .toEqual((blueprint.program as Json[]).map((p) => p.id).sort());
    appDraws = {};
    for (const p of rep.programs as Json[]) {
      const d = p.draw ?? {};
      expect(Number.isInteger(d.draws) && Number.isInteger(d.instances),
        `${p.id}: the app's report.json gives draw.draws and draw.instances (${JSON.stringify(d)})`).toBe(true);
      // Above 0 is what drawn means: a program that the app does not draw is a broken fixture.
      expect(d.draws, `${p.id}: the app drew it (draws ${d.draws}, instances ${d.instances})`).toBeGreaterThan(0);
      appDraws[p.id] = { state: String(d.state), step: Number(d.resource_step), draws: d.draws, instances: d.instances };
    }
  }
  const consoleLines: string[] = [];
  page.on('console', (m) => consoleLines.push(`[${m.type()}] ${m.text()}`));
  page.on('pageerror', (e) => consoleLines.push(`[pageerror] ${e.message}`));
  await mockApp(page, app, WASM);
  await page.setViewportSize({ width: W, height: 800 });
  await openBlueprint(page, INSTRUMENT_ID);
  const shot = await composite(page, step, nPrograms, consoleLines, appDraws);
  const web = new Uint8Array(Buffer.from(shot.rgba, 'base64'));
  expect(web.length).toBe(W * H * 4);

  // The page alone: every leaf drawn, both programs drawn by the module, the control's state shown.
  const state = shot.state;
  for (const [id, m] of Object.entries(shot.programs) as [string, Json][]) {
    expect(m.mounted, `${id}: the module is mounted`).toBe(true);
    for (const p of m.programs) expect(p.module, `${id}/${p.id}: ${p.code}`).toBe('running');
  }
  expect(state.controls.length).toBe((blueprint.control ?? []).length);
  for (const c of state.controls) expect(c.enabled).toBe(false);
  expect(app.requests.every((r) => r.name === 'blueprint.get' || r.name === 'panel.data' || r.name.startsWith('GET caliper-views'))).toBe(true);

  // The app's side.
  const write = (name: string, png: Buffer) => {
    fs.writeFileSync(shotPath(info, name), png);
    if (CAPTURES) {
      fs.mkdirSync(CAPTURES, { recursive: true });
      fs.writeFileSync(path.join(CAPTURES, `${name}.png`), png);
    }
  };
  if (!rep || !appDraws) {
    const why = fs.existsSync(skipped) ? fs.readFileSync(skipped, 'utf8').trim() : `no app side in ${APP}`;
    write('parity-dashboard-browser', encodePng(W, H, web));
    appSideMissing(info, why);
  }
  // The draws of each program: its counts at the publish whose picture the capture took, the app's exactly.
  const accepted = Object.values(shot.accepted).flat();
  for (const [id, a] of Object.entries(appDraws)) {
    const mine = accepted.find((p) => p.id === id);
    console.log(`[${info.project.name}] dashboard draws ${id}: browser draws ${mine?.draws} instances ${mine?.instances}, ` +
      `app draws ${a.draws} instances ${a.instances}`);
    expect(mine, `${id}: the browser's module reports it at the publish of its picture`).toBeDefined();
    expect({ draws: mine!.draws, instances: mine!.instances },
      `${id}: draws ${mine!.draws} in the browser, ${a.draws} in the app; instances ${mine!.instances} in the browser, ${a.instances} in the app`)
      .toEqual({ draws: a.draws, instances: a.instances });
  }
  expect([rep.width, rep.height]).toEqual([W, H]);
  expect(rep.step).toBe(step);
  const appPx = new Uint8Array(fs.readFileSync(path.join(APP, 'app', 'dashboard.rgba')));
  expect(appPx.length).toBe(W * H * 4);

  // The layout: every leaf on the app's rectangle, the same tab strips and labels.
  const rect = (r: Json) => [r.x, r.y, r.w, r.h];
  const pageLeaves = [...state.panels, ...state.controls];
  for (const l of rep.layout as Json[]) {
    const mine = pageLeaves.find((p: Json) => p.id === l.id);
    expect(mine, `the page shows ${l.id}`).toBeDefined();
    expect(rect(mine.rect), `${l.id} on the app's rectangle`).toEqual(rect(l.rect));
  }
  expect(state.tabs.map((t: Json) => t.labels)).toEqual((rep.tabs as Json[]).map((t) => t.labels));
  // The strings: every panel's title at the app's place for it, the legend's names, the toggle's text. The app puts a
  // title at (x + pad, y + (hh - size) / 2) and rounds both to whole pixels (text_at), with the strip's height
  // hh = min(h, round(size + 9 * scale)) and pad = round(8 * scale) (src/host/blueprint_runtime/blueprint_runtime.cpp:1150,
  // :1183, :1194 and :73). Here the UI size is 15 (web/src/blueprint/look.ts:41) at text scale 1
  // (tests/draw_parity/dashboard_parity_app.cpp:273). The page computes the same place (web/src/blueprint/draw.ts:151,
  // :153, :161) and logs the rounded top left corner (look.ts:89), thus the place is equal exactly.
  const drawn = (s: string) => shot.texts.filter((t) => t.s === s);
  const layout: Record<string, unknown> = {};
  metrics.layout = layout;
  const UI_SIZE = 15, SCALE = 1;
  for (const l of rep.layout as Json[]) {
    if (l.control || l.tab) continue;
    const title = state.panels.find((p: Json) => p.id === l.id).title;
    const hh = Math.min(l.rect.h, Math.round(UI_SIZE + 9 * SCALE));
    const place = [Math.round(l.rect.x + Math.round(8 * SCALE)), Math.round(l.rect.y + (hh - UI_SIZE) / 2)];
    const places = drawn(title).map((t) => [t.x, t.y]);
    layout[`title ${l.id}`] = { app: place, browser: places };
    expect(places, `the title "${title}" of ${l.id} at the app's place ${place}`).toContainEqual(place);
  }
  for (const [panel, lines] of Object.entries(state.lines) as [string, { name: string }[]][])
    if (lines.length > 1) for (const l of lines) expect(drawn(l.name).length, `${panel}: the legend names ${l.name}`).toBeGreaterThan(0);
  for (const c of state.controls) expect(drawn(c.text.split('  ')[0]).length + drawn(c.text).length).toBeGreaterThan(0);
  // The labels that the programs' text tables give, which each module draws over its scene with the app's own
  // placement code: each scene where the app's drew, the same strings, each in a box within a pixel of the app's.
  const appLabels: Record<string, TextBox[]> = {};
  for (const [panel, list] of Object.entries((rep.labels ?? {}) as Record<string, Json[]>)) {
    appLabels[panel] = list.map((l) => ({ s: l.text, x: l.x0, y: l.y0, w: l.x1 - l.x0, h: l.y1 - l.y0 }));
    const at = (rep.scenes as Record<string, number[]>)[panel], mine = shot.scenes[panel];
    expect(mine, `the module of ${panel} draws`).toBeDefined();
    layout[`scene ${panel}`] = { app: at, browser: mine };
    // Measured equal on both adapters: whole pixels on both sides.
    expect(mine, `${panel}: its scene on the app's rectangle`).toEqual(at);
    const web = shot.labels[panel] ?? [];
    // Each label: the same string in the same box, exactly, as the same placement code gives it on both sides.
    const boxes = (list: TextBox[]) => list.map((l) => [l.s, l.x, l.y, l.w, l.h] as const).sort((a, b) => (a.join() < b.join() ? -1 : 1));
    layout[`labels ${panel}`] = { app: boxes(appLabels[panel]), browser: boxes(web) };
    expect(boxes(web), `${panel}: the labels' strings and boxes`).toEqual(boxes(appLabels[panel]));
    console.log(`[${info.project.name}] dashboard labels ${panel}: ${appLabels[panel].length} in the app, ${web.length} in the browser, ` +
      'every string in the app\'s box');
  }
  expect(Object.keys(appLabels).sort(), 'the scene panels whose labels the app reports').toEqual(
    state.panels.filter((p: Json) => p.primitive === 'scene').map((p: Json) => p.id).sort());

  // The pixels, with the text masked: the page's strings and the labels over the scenes, of both sides.
  // Page text boxes from globalThis.caliperTextLog are grown by 1 px: look.ts:88-89 rounds origins with
  // Math.round and places the baseline at top + size * ASCENT, whereas ImFont::RenderText truncates origins
  // with IM_TRUNC (third_party/imgui/imgui_draw.cpp:5823-5824) and ceilings ascent with ImCeil (:4768),
  // shifting ImPlot ticks, legend text, and mono descenders by up to 1 px relative to the logged box
  // (measured on this fixture: 39 differing glyph pixels in the 1 px ring, 0 in the 2 px ring on SwiftShader
  // and WebGPU). Scene labels run the same ImGui code on both sides and DrawnLabel already includes the 1 px
  // shadow (src/host/live/scene_overlays.cpp:159), so their exact boxes need 0 px growth (0 differing pixels
  // outside them).
  const PAGE_TEXT_MASK_PAD = 1;
  const mask = new Uint8Array(W * H);
  const maskBoxes = (boxes: TextBox[], pad: number) => {
    for (const t of boxes)
      for (let y = Math.max(0, Math.floor(t.y) - pad); y < Math.min(H, Math.ceil(t.y + t.h) + pad); y++)
        for (let x = Math.max(0, Math.floor(t.x) - pad); x < Math.min(W, Math.ceil(t.x + t.w) + pad); x++) mask[y * W + x] = 1;
  };
  maskBoxes(shot.texts, PAGE_TEXT_MASK_PAD);
  maskBoxes([...Object.values(appLabels).flat(), ...Object.values(shot.labels).flat()], 0);
  // The regions: each panel and control on the app's rectangle, each tab strip, and the rest (the splitters).
  const names = ['rest'], kinds = ['rest'], region = new Uint8Array(W * H);
  const paint = (r: { x: number; y: number; w: number; h: number }, name: string, kind: string) => {
    const i = names.length;
    names.push(name);
    kinds.push(kind);
    for (let y = Math.max(0, Math.round(r.y)); y < Math.min(H, Math.round(r.y + r.h)); y++)
      for (let x = Math.max(0, Math.round(r.x)); x < Math.min(W, Math.round(r.x + r.w)); x++) region[y * W + x] = i;
  };
  for (const l of rep.layout as Json[]) {
    const primitive = l.control ? 'control' : state.panels.find((p: Json) => p.id === l.id)?.primitive;
    paint(l.rect, l.id, primitive === 'scene' ? 'program' : primitive === 'series' ? 'plot' : String(primitive));
  }
  for (const t of rep.tabs as Json[]) paint(t.bar, `tabs ${t.path}`, 'tabs');
  const c = compare(appPx, web, mask, region, names);
  const side = new Uint8Array(W * 3 * H * 4);
  for (let y = 0; y < H; y++) {
    side.set(appPx.subarray(y * W * 4, (y + 1) * W * 4), (y * 3 * W) * 4);
    side.set(web.subarray(y * W * 4, (y + 1) * W * 4), (y * 3 * W + W) * 4);
    side.set(c.diff.subarray(y * W * 4, (y + 1) * W * 4), (y * 3 * W + 2 * W) * 4);
  }
  write('parity-dashboard', encodePng(3 * W, H, side));
  const share = (v: number) => Math.round(v * 1e6) / 1e6;
  metrics.picture = { interior: c.interior, edge: c.edge, edgeDiffer: c.edgeDiffer, differShare: share(c.differShare),
    masked: c.masked, strings: shot.texts.length, frame: shot.frame, color: c.color.summary() };
  console.log(`[${info.project.name}] dashboard: interior ${c.interior} px, over ΔE*ab ${DELTA_E_JND} ${c.color.over} ` +
    `(largest ${c.color.maxDeltaE.toFixed(3)}), another alpha ${c.color.alphaUnequal}; edge ${c.edge} px, of which ` +
    `${c.edgeDiffer} took neither side (${(100 * c.differShare).toFixed(3)} % of the picture, reported); text masked ` +
    `${c.masked} px in ${shot.texts.length} strings; frame ${shot.frame}`);
  // Each region on its own: the color rule and the alpha of its interior pixels gate, its share of differing edge
  // pixels is reported.
  const failed: string[] = [];
  const regions: Record<string, unknown> = {};
  c.regions.forEach((r, i) => {
    const edgeShare = r.area ? r.edgeDiffer / r.area : 0;
    regions[names[i]] = { kind: kinds[i], area: r.area, interior: r.interior, edge: r.edge, edgeDiffer: r.edgeDiffer,
      differShare: share(edgeShare), masked: r.masked, color: r.color.summary() };
    console.log(`[${info.project.name}] dashboard ${kinds[i]} ${names[i]}: ${r.area} px, interior ${r.interior}, ` +
      `over ΔE*ab ${DELTA_E_JND} ${r.color.over} (largest ${r.color.maxDeltaE.toFixed(3)}), another alpha ` +
      `${r.color.alphaUnequal}, edge ${r.edge}, neither side ${r.edgeDiffer} (${(100 * edgeShare).toFixed(3)} %, reported), ` +
      `text masked ${r.masked}`);
    if (r.color.over || r.color.alphaUnequal) failed.push(`${names[i]}: ${r.color.describe()}`);
  });
  metrics.regions = regions;
  expect(failed, 'every region within its rule').toEqual([]);
});
