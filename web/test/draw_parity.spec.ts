// The pixel comparison between the app and the browser module (design/programmable-graphics.md,
// Pixel Comparison). The app's side (tests/draw_parity/draw_parity_app.mm, ctest
// caliper_draw_parity_app) wrote a fixture of wire frames, two instances of pieces
// (attention_field and ring_arcs) as PROGRAM sets and one recorded version of each resource
// as RESOURCE, and drew it with the app's draw runtime on its Metal device. Here the WebAssembly
// views draw the same frames with the same runtime on WebGPU in headless Chromium, at 512 by 512
// with the same fixed camera, and the test compares the color and the ID targets:
//
//   - an interior pixel, whose 3 by 3 neighborhood has one ID (pick id and item) in both images,
//     has the same color in both under the one color rule of color.ts: a CIELAB difference ΔE*ab
//     of at most 2.3 (its source is in color.ts) and the same alpha;
//   - the ID of each interior pixel is the same;
//   - an edge pixel may differ in any way. The edge pixels that differ under the rule and take
//     neither side of the edge are counted, and their share of the image is printed and recorded
//     (parity-metrics), not gated.
//
// Before the pixels, the test compares the draws: both sides run the same caliper_draw::DrawRuntime
// on the same frames, so the draw records of each program's frame and the sum of their instance
// counts equal the app's (<fixture>/app/counts.json) exactly. The pixels off the background and
// those with the program's ID are printed beside the app's (app/report.txt), not gated.
//
// Two readings of the rules, because the fixture's arcs are thin and each is an item of its own:
// about a quarter of the arcs' picture lies next to another ID, so the test prints the share of all
// edge pixels beside the share of those that differ. An edge pixel that took a side, that is whose
// color in one picture has the color of a pixel of its 3 by 3 neighborhood in the other under the
// rule, as the scene rows' parity rules allow, does not count. And an offscreen target has no ID
// that tells its edges: the arcs rasterized at half size into the glow target can cover a texel in
// one renderer and not in the other, and the bloom spreads that texel over its neighborhood. Thus a
// pixel that the app's bloom mask lights and that is over ΔE*ab 2.3 counts as an edge pixel of the
// glow target, in the reported share, and the test prints how many there are. The perceptual rule
// does not cover these pixels: on SwiftShader, 392 of the 45,283 interior pixels in tower_arcs's
// bloom are over 2.3, up to ΔE*ab 24.9, while WebGPU shows no difference in the bloom. The alpha of
// a bloom pixel must still be equal, and the draw counts above gate the bloom passes exactly.
//
// Two more programs of the fixture must be refused by the browser module: a piece whose draw.wgsl
// WebGPU does not compile (program.browser_refused, with the line of the file), and a pin whose
// hash the files do not have (piece.hash_mismatch). Each comparison is saved as
// parity-<program>.png, the app's picture, the browser's and their difference side by side, under
// the shots folder and CALIPER_DRAW_PARITY_CAPTURES when set. Each test records its figures, the
// gated and the reported ones, as parity-metrics-<test>-<project>.json in the same folders, as an
// attachment of the test and as one line `metrics <project> <test> <json>` (recordParityMetrics in
// util.ts).
//
// The fixture comes from CALIPER_DRAW_PARITY_DIR (the folder the tool wrote), the WebAssembly views
// from CALIPER_WASM_DIR, else python/caliper/_web. Where the app's side had no Metal device it wrote
// the frames only. The browser then draws them and checks its refusals and the size of its pictures,
// and the test ends as below, because no count of the app exists to compare. A test without the
// fixture, the views or the app's pictures is reported as skipped with the reason, and it fails
// with CALIPER_REQUIRE_PARITY_APP=1, as in CI.
//
// The live path: tests/draw_parity/serve_fixture.py serves the same frames as a producer of a run
// relays them to a viewer that announced resources, with a scene view for each panel. The module's
// network source takes PROGRAM and RESOURCE, checks each draw half, and its scene view "tower" draws
// the arcs; the refused programs report their codes. The view is saved as parity-live-tower.png.
//
// The scene comparison: the scene fixtures that caliper_scene_parity_app drew with the app's scene
// view and the library pieces into <fixture>/scene, drawn by the module's scene view on WebGPU and
// compared under the same rules, with the counts of the shapes of the same frame and the hits of
// picks (the last test of this file). Each comparison is saved as scene-parity-<fixture>.png.

import { test, expect } from '@playwright/test';
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import zlib from 'node:zlib';
import { appSideMissing, recordParityMetrics, REPO, serve, shotPath, WEB } from './util.js';
import { ColorStats, DELTA_E_JND, pixelDeltaE, sameColor } from './color.js';

const WASM = process.env.CALIPER_WASM_DIR ?? path.join(REPO, 'python', 'caliper', '_web');
const FILES = ['caliper-views-loader.js', 'caliper-views.js', 'caliper-views.wasm'];
const FIXTURE = process.env.CALIPER_DRAW_PARITY_DIR ?? '';
const CAPTURES = process.env.CALIPER_DRAW_PARITY_CAPTURES ?? '';
const BACKGROUND = [0x14, 0x18, 0x20, 0xff];
const PYTHON = process.env.CALIPER_PYTHON ?? path.join(REPO, '.venv', 'bin', 'python');

test.beforeEach(({}, info) => {
  test.skip(info.project.name === 'canvas2d', 'the WebAssembly views need a WebGPU adapter');
  if (!FILES.every((f) => fs.existsSync(path.join(WASM, f)))) appSideMissing(info, `needs the WebAssembly views in ${WASM}`);
  if (!FIXTURE || !fs.existsSync(path.join(FIXTURE, 'frames.bin')))
    appSideMissing(info, 'needs the fixture of caliper_draw_parity_app in CALIPER_DRAW_PARITY_DIR');
});

interface PlanProgram { id: string; pick_id: number; expect: string; line?: number }
interface Plan { size: number; frames: number; step: number; programs: PlanProgram[] }
interface Drawn {
  code: string; message: string; where: string; line: number; column: number; color: string; ids: string;
  /** The draw records of the program's last encoded frame and the sum of their instance counts. */
  draws: number; instances: number;
}
/** The app's counts of each program that it drew (<fixture>/app/counts.json), as Drawn has them. */
type Counts = Record<string, { draws: number; instances: number }>;

/** The app's counts, or null when the app drew nothing; fails when the app drew (app/report.txt) without them. */
function appCounts(): Counts | null {
  if (!fs.existsSync(path.join(FIXTURE, 'app', 'report.txt'))) return null;
  const file = path.join(FIXTURE, 'app', 'counts.json');
  if (!fs.existsSync(file))
    throw new Error(`the app drew (app/report.txt) but wrote no ${file}: its tool is older than the counts of draws`);
  return JSON.parse(fs.readFileSync(file, 'utf8')) as Counts;
}

/** The app's line of each program in app/report.txt: `<id> drawn WxH lit N picked N bloom N`. */
function appReport(): Record<string, { lit: number; picked: number }> {
  const out: Record<string, { lit: number; picked: number }> = {};
  const file = path.join(FIXTURE, 'app', 'report.txt');
  if (!fs.existsSync(file)) return out;
  for (const line of fs.readFileSync(file, 'utf8').split('\n')) {
    const m = /^(\S+) drawn \d+x\d+ lit (\d+) picked (\d+)/.exec(line);
    if (m) out[m[1]] = { lit: Number(m[2]), picked: Number(m[3]) };
  }
  return out;
}

// A PNG of RGBA8 pixels (no filter, one IDAT), for the captures.
function encodePng(width: number, height: number, rgba: Uint8Array): Buffer {
  const crcTable = Array.from({ length: 256 }, (_, n) => {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    return c >>> 0;
  });
  const crc = (b: Buffer) => {
    let c = 0xffffffff;
    for (const x of b) c = crcTable[(c ^ x) & 0xff] ^ (c >>> 8);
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
  for (let y = 0; y < height; y++)
    Buffer.from(rgba.buffer, rgba.byteOffset + y * width * 4, width * 4).copy(raw, y * (width * 4 + 1) + 1);
  return Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), chunk('IHDR', head),
    chunk('IDAT', zlib.deflateSync(raw)), chunk('IEND', Buffer.alloc(0))]);
}

interface Comparison {
  interior: number; edge: number; edgeShare: number; edgeOver: number; edgeDiffer: number; differShare: number;
  idMismatch: number; diff: Uint8Array;
  kind: Uint8Array;   // for each pixel: 0 interior, 1 edge, 2 an edge pixel that differs and took neither side
  beneath: number;    // pixels of a translucent program over the rule that took a side
  /** The interior pixels outside the bloom under the color rule. */
  color: ColorStats;
  /** The interior pixels that the bloom lights: those over ΔE*ab 2.3 are edge pixels of the glow target. */
  bloom: ColorStats;
}

// The rules of the plan over two pictures and their ID targets; `bloom` marks the pixels that the
// glow lights. With `noIdIsEdge`, a pixel without an ID in either picture is an edge pixel: in a
// scene, the ground and the shapes that the built-in draw draws write no ID. A pixel inside the ID of
// a program in `translucent` shows the shapes beneath it, or the edges of a box over its translucent
// faces, whose edges that ID hides: over the rule, it is an edge pixel when it took a side. The one
// color rule (color.ts) tells both the pixels that pass and the colors that count as the same for a
// side.
function compare(size: number, app: Uint8Array, appIds: Uint32Array, web: Uint8Array, webIds: Uint32Array,
  bloom: Uint8Array, noIdIsEdge = false, translucent: Set<number> = new Set()): Comparison {
  const c: Comparison = { interior: 0, edge: 0, edgeShare: 0, edgeOver: 0, edgeDiffer: 0, differShare: 0, idMismatch: 0,
    diff: new Uint8Array(size * size * 4), kind: new Uint8Array(size * size), beneath: 0,
    color: new ColorStats(), bloom: new ColorStats() };
  const sameAround = (ids: Uint32Array, x: number, y: number) => {
    const p = y * size + x;
    for (let dy = -1; dy <= 1; dy++)
      for (let dx = -1; dx <= 1; dx++) {
        const nx = x + dx, ny = y + dy;
        if (nx < 0 || ny < 0 || nx >= size || ny >= size) continue;
        const q = ny * size + nx;
        if (ids[2 * q] !== ids[2 * p] || ids[2 * q + 1] !== ids[2 * p + 1]) return false;
      }
    return true;
  };
  // Whether the color of `a` at (x, y) is the color of a pixel of `b` in its 3 by 3 neighborhood, under the rule.
  const tookSide = (a: Uint8Array, b: Uint8Array, x: number, y: number) => {
    const p = 4 * (y * size + x);
    for (let dy = -1; dy <= 1; dy++)
      for (let dx = -1; dx <= 1; dx++) {
        const nx = x + dx, ny = y + dy;
        if (nx < 0 || ny < 0 || nx >= size || ny >= size) continue;
        if (sameColor(a, p, b, 4 * (ny * size + nx))) return true;
      }
    return false;
  };
  for (let y = 0; y < size; y++)
    for (let x = 0; x < size; x++) {
      const p = y * size + x, o = 4 * p;
      const e = pixelDeltaE(app, o, web, o);
      const same = e <= DELTA_E_JND && app[o + 3] === web[o + 3];
      const sided = !same && (tookSide(web, app, x, y) || tookSide(app, web, x, y));
      const glow = bloom[p] === 1;
      const inside = sameAround(appIds, x, y) && sameAround(webIds, x, y) &&
        !(noIdIsEdge && (appIds[2 * p] === 0 || webIds[2 * p] === 0));
      const beneath = inside && translucent.has(appIds[2 * p]) && sided;
      if (beneath) c.beneath++;
      const interior = inside && !beneath;
      c.diff[o + 3] = 255;
      if (!interior) {
        c.edge++;
        const differs = !same && !sided;
        if (!same) c.edgeOver++;
        if (differs) c.edgeDiffer++;
        c.kind[p] = differs ? 2 : 1;
        // An edge pixel: grey, brighter over the rule, yellow when it took neither side.
        if (differs) { c.diff[o] = 255; c.diff[o + 1] = 220; }
        else c.diff[o] = c.diff[o + 1] = c.diff[o + 2] = same ? 40 : 110;
        continue;
      }
      c.interior++;
      (glow ? c.bloom : c.color).add(app, web, o, x, y, e);
      const idSame = appIds[2 * p] === webIds[2 * p] && appIds[2 * p + 1] === webIds[2 * p + 1];
      if (!idSame) c.idMismatch++;
      // The difference: red over the rule or for another ID, else ΔE*ab times 40.
      if (!same || !idSame) c.diff[o] = 255;
      else c.diff[o] = c.diff[o + 1] = c.diff[o + 2] = Math.min(255, Math.round(e * 40));
    }
  c.edgeShare = c.edge / (size * size);
  c.differShare = (c.edgeDiffer + c.bloom.over) / (size * size);
  return c;
}

/** The figures of a comparison for the metrics: the gated counts and the reported shares. */
function figures(c: Comparison): Record<string, unknown> {
  const share = (v: number) => Math.round(v * 1e6) / 1e6;
  return { interior: c.interior, edge: c.edge, edgeShare: share(c.edgeShare), edgeOver: c.edgeOver, edgeDiffer: c.edgeDiffer,
    differShare: share(c.differShare), beneath: c.beneath, idMismatch: c.idMismatch, color: c.color.summary(),
    bloom: c.bloom.summary() };
}

test('the browser module draws the fixture of pieces as the app does, within the tolerances', { tag: '@nightly' }, async ({ page }, info) => {
  test.setTimeout(240_000);
  const plan = JSON.parse(fs.readFileSync(path.join(FIXTURE, 'plan.json'), 'utf8')) as Plan;
  const frames = fs.readFileSync(path.join(FIXTURE, 'frames.bin'));
  const appDrew = fs.existsSync(path.join(FIXTURE, 'app', 'report.txt'));
  const counts = appCounts(), appLines = appReport();
  const metrics: { programs: Record<string, unknown> } = { programs: {} };
  const site = await serve(WEB, (name) => (FILES.includes(name.slice(1)) ? path.join(WASM, name.slice(1)) : null));
  try {
    await page.goto(`${site.origin}/test/blank.html`);
    const got = await page.evaluate(async ({ base, frames, plan }) => {
      type M = { caliperStats?: Record<string, string>; caliperDrawParity?: Record<string, {
                   code: string; message: string; where: string; line: number; column: number;
                   color: Uint8Array; ids: Uint8Array; draws: number; instances: number }>;
                 HEAPU8: Uint8Array; _malloc(n: number): number; _free(p: number): void;
                 _caliper_views_draw_parity(frames: number, n: number, plan: number): number;
                 _caliper_views_destroy(): void; stringToNewUTF8(s: string): number };
      const { preloadCaliperViews } = await import(base + 'caliper-views-loader.js');
      const { factory, wasm } = await preloadCaliperViews(base);
      const canvas = document.createElement('canvas');
      canvas.style.width = '64px';
      canvas.style.height = '64px';
      document.body.append(canvas);
      const m: M = await factory({
        canvas, caliperConfig: { src: '' },
        instantiateWasm: (imports: WebAssembly.Imports, receive: (i: WebAssembly.Instance, m: WebAssembly.Module) => void) => {
          WebAssembly.instantiate(wasm as WebAssembly.Module, imports).then((i) => receive(i, wasm));
          return {};
        },
        print: () => {}, printErr: () => {},
      });
      // Waits on what the module publishes each frame, never on a fixed time.
      const until = async (f: () => boolean) => {
        for (let i = 0; i < 6000 && !f(); i++) await new Promise((ok) => requestAnimationFrame(() => ok(null)));
        return f();
      };
      const base64 = (b: Uint8Array) => {
        let s = '';
        for (let i = 0; i < b.length; i += 0x8000) s += String.fromCharCode(...b.subarray(i, i + 0x8000));
        return btoa(s);
      };
      if (!(await until(() => Number(m.caliperStats?.gfxReady) === 1)))
        return { report: `no layer: ${JSON.stringify(m.caliperStats ?? {})}`, drawn: {}, errors: '', adapter: '' };
      const bytes = Uint8Array.from(atob(frames), (ch) => ch.charCodeAt(0));
      const p = m._malloc(bytes.length);
      m.HEAPU8.set(bytes, p);
      const q = m.stringToNewUTF8(plan);
      const started = m._caliper_views_draw_parity(p, bytes.length, q);
      m._free(p);
      m._free(q);
      if (started) await until(() => !!m.caliperStats?.drawParity);
      const drawn: Record<string, unknown> = {};
      for (const [id, r] of Object.entries(m.caliperDrawParity ?? {}))
        drawn[id] = { code: r.code, message: r.message, where: r.where, line: r.line, column: r.column,
          color: base64(r.color), ids: base64(r.ids), draws: r.draws, instances: r.instances };
      const out = { report: m.caliperStats?.drawParity ?? 'fail no report', drawn,
        errors: m.caliperStats?.gfxErrors ?? '', adapter: m.caliperStats?.featureLevel ?? '' };
      m._caliper_views_destroy();
      canvas.remove();
      return out;
    }, { base: `${site.origin}/`, frames: frames.toString('base64'), plan: JSON.stringify(plan) });

    console.log(`[${info.project.name}] draw parity: ${got.report} (device ${got.adapter})`);
    expect(got.report, 'every program drew or was refused as the plan expects').toMatch(/^ok /);
    expect(got.errors, 'WebGPU reported no error of the drawn programs').toBe('');
    const drawn = got.drawn as Record<string, Drawn>;
    const size = plan.size;
    for (const pp of plan.programs) {
      const r = drawn[pp.id];
      expect(r, pp.id).toBeTruthy();
      if (pp.expect) {
        console.log(`[${info.project.name}] ${pp.id}: ${r.code} at ${r.where} line ${r.line}: ${r.message}`);
        expect(r.code, pp.id).toBe(pp.expect);
        if (pp.line) {
          expect(r.where, pp.id).toBe('draw.passes[0]');
          expect(r.line, `${pp.id}: the line of draw.wgsl`).toBe(pp.line);
          expect(r.message, pp.id).toContain(`draw.wgsl line ${pp.line}`);
        }
        continue;
      }
      expect(r.code, `${pp.id}: ${r.message}`).toBe('');
      const web = new Uint8Array(Buffer.from(r.color, 'base64'));
      const webIdBytes = Buffer.from(r.ids, 'base64');
      expect(web.length, pp.id).toBe(size * size * 4);
      expect(webIdBytes.length, pp.id).toBe(size * size * 8);
      const webIds = new Uint32Array(webIdBytes.buffer, webIdBytes.byteOffset, size * size * 2);
      let lit = 0, picked = 0;
      for (let i = 0; i < size * size; i++) {
        if (web[4 * i] !== BACKGROUND[0] || web[4 * i + 1] !== BACKGROUND[1] || web[4 * i + 2] !== BACKGROUND[2]) lit++;
        if (webIds[2 * i] === pp.pick_id) picked++;
      }
      // The pixels off the background and those with the program's ID, beside the app's (app/report.txt): printed,
      // not gated, because the pixel rules below compare the pictures themselves.
      const a = counts?.[pp.id], line = appLines[pp.id];
      const programMetrics: Record<string, unknown> = { lit: { browser: lit, app: line?.lit ?? null },
        picked: { browser: picked, app: line?.picked ?? null }, draws: { browser: r.draws, app: a?.draws ?? null },
        instances: { browser: r.instances, app: a?.instances ?? null } };
      metrics.programs[pp.id] = programMetrics;
      console.log(`[${info.project.name}] ${pp.id}: lit ${lit} in the browser, ${line?.lit ?? 'none'} in the app; ` +
        `with its ID ${picked} in the browser, ${line?.picked ?? 'none'} in the app; draws ${r.draws} and instances ` +
        `${r.instances} in the browser, ${a ? `${a.draws} and ${a.instances}` : 'none'} in the app`);
      if (!counts) {
        fs.writeFileSync(shotPath(info, `parity-${pp.id}-browser`), encodePng(size, size, web));
        continue;
      }
      // The draws: both sides run the same caliper_draw::DrawRuntime on the same frames, thus the draw records of the
      // program's frame and the sum of their instance counts are the app's exactly. Above 0 is what drawn means.
      expect(a, `${pp.id}: the app's counts.json has it`).toBeDefined();
      expect(a!.draws, `${pp.id}: the app drew it (draws ${a!.draws}, instances ${a!.instances})`).toBeGreaterThan(0);
      expect({ draws: r.draws, instances: r.instances },
        `${pp.id}: draws ${r.draws} in the browser, ${a!.draws} in the app; instances ${r.instances} in the browser, ${a!.instances} in the app`)
        .toEqual({ draws: a!.draws, instances: a!.instances });
      const app = new Uint8Array(fs.readFileSync(path.join(FIXTURE, 'app', `${pp.id}.color`)));
      const appIdBytes = fs.readFileSync(path.join(FIXTURE, 'app', `${pp.id}.id`));
      const appIds = new Uint32Array(appIdBytes.buffer, appIdBytes.byteOffset, size * size * 2);
      const bloom = new Uint8Array(fs.readFileSync(path.join(FIXTURE, 'app', `${pp.id}.bloom`)));
      const c = compare(size, app, appIds, web, webIds, bloom);
      const side = new Uint8Array(size * 3 * size * 4);
      for (let y = 0; y < size; y++) {
        side.set(app.subarray(y * size * 4, (y + 1) * size * 4), (y * 3 * size) * 4);
        side.set(web.subarray(y * size * 4, (y + 1) * size * 4), (y * 3 * size + size) * 4);
        side.set(c.diff.subarray(y * size * 4, (y + 1) * size * 4), (y * 3 * size + 2 * size) * 4);
      }
      const png = encodePng(size * 3, size, side);
      fs.writeFileSync(shotPath(info, `parity-${pp.id}`), png);
      if (CAPTURES) {
        fs.mkdirSync(CAPTURES, { recursive: true });
        fs.writeFileSync(path.join(CAPTURES, `parity-${pp.id}-${info.project.name}.png`), png);
      }
      Object.assign(programMetrics, figures(c));
      console.log(`[${info.project.name}] ${pp.id}: interior ${c.interior}, edge ${c.edge} ` +
        `(${(100 * c.edgeShare).toFixed(3)} %, ${c.edgeOver} of them over the rule, ${c.edgeDiffer} of those on ` +
        `neither side), largest ΔE*ab ${c.color.maxDeltaE.toFixed(3)} (${c.color.over} over ${DELTA_E_JND}), ` +
        `in the bloom ${c.bloom.maxDeltaE.toFixed(3)} (${c.bloom.over} over ${DELTA_E_JND}, edges of the glow target), ` +
        `another alpha ${c.color.alphaUnequal + c.bloom.alphaUnequal}, differing edge pixels ` +
        `${(100 * c.differShare).toFixed(3)} % of the image (reported), other IDs ${c.idMismatch}`);
      expect(c.color.over, `${pp.id}: interior pixels outside the bloom over the color rule: ${c.color.describe()}`).toBe(0);
      expect(c.color.alphaUnequal + c.bloom.alphaUnequal,
        `${pp.id}: interior pixels with another alpha: ${c.color.describe()}; in the bloom ${c.bloom.describe()}`).toBe(0);
      expect(c.idMismatch, `${pp.id}: interior pixels with another ID`).toBe(0);
    }
    if (!appDrew) {
      appSideMissing(info, fs.existsSync(path.join(FIXTURE, 'skipped.txt'))
        ? fs.readFileSync(path.join(FIXTURE, 'skipped.txt'), 'utf8').trim() : 'the app drew no picture');
    }
  } finally {
    site.close();
    await recordParityMetrics(info, 'pieces', metrics);
  }
});

test('the module draws the draw halves that PROGRAM and RESOURCE bring over its connection, and refuses the bad ones', { tag: '@nightly' }, async ({ page }, info) => {
  test.skip(!fs.existsSync(PYTHON), 'needs a Python with numpy and websockets (CALIPER_PYTHON)');
  test.setTimeout(240_000);
  // The live path draws the same programs of the same fixture as the test above, with the same runtime, thus the
  // app's counts of each program that the shown view holds are the live counts too. Null when the app drew nothing.
  const counts = appCounts();
  const metrics: Record<string, unknown> = {};
  const proc = spawn(PYTHON, [path.join(REPO, 'tests', 'draw_parity', 'serve_fixture.py'), '--fixture', FIXTURE],
    { stdio: ['ignore', 'pipe', 'inherit'], env: { ...process.env, PYTHONPATH: path.join(REPO, 'python') } });
  const site = await serve(WEB, (name) => (FILES.includes(name.slice(1)) ? path.join(WASM, name.slice(1)) : null));
  try {
    const url = await new Promise<string>((ok, fail) => {
      proc.once('exit', (code) => fail(new Error(`serve_fixture.py exited with ${code}`)));
      readline.createInterface({ input: proc.stdout! }).on('line', (line) => {
        if (line.startsWith('{')) ok((JSON.parse(line) as { url: string }).url);
      });
    });
    // Opt-in for a check on a slow machine: CALIPER_CPU_THROTTLE=6 slows the page six times.
    const throttle = Number(process.env.CALIPER_CPU_THROTTLE ?? 1);
    if (throttle > 1) {
      const cdp = await page.context().newCDPSession(page);
      await cdp.send('Emulation.setCPUThrottlingRate', { rate: throttle });
    }
    await page.goto(`${site.origin}/test/blank.html`);
    const programs = await page.evaluate(async ({ base, src, view, counts }) => {
      type M = { caliperStats?: Record<string, string>; _caliper_views_destroy(): void };
      const { preloadCaliperViews } = await import(base + 'caliper-views-loader.js');
      const { factory, wasm } = await preloadCaliperViews(base);
      const canvas = document.createElement('canvas');
      canvas.id = 'live';
      canvas.style.width = '480px';
      canvas.style.height = '480px';
      document.body.append(canvas);
      const m: M = await factory({
        canvas, caliperConfig: { src, view, kind: 'scene' },
        instantiateWasm: (imports: WebAssembly.Imports, receive: (i: WebAssembly.Instance, m: WebAssembly.Module) => void) => {
          WebAssembly.instantiate(wasm as WebAssembly.Module, imports).then((i) => receive(i, wasm));
          return {};
        },
        print: () => {}, printErr: () => {},
      });
      (window as unknown as { liveViews: M }).liveViews = m;
      type P = { id: string; panel: string; state: string; code: string; message: string; where: string; line: number;
                 frames: number; draws: number; instances: number };
      const list = () => JSON.parse(m.caliperStats?.programs ?? '[]') as P[];
      const of = (id: string) => list().find((p) => p.id === id);
      // The programs that the view shows: those of its panel, of them the ones that the app drew when it drew.
      const shown = () => list().filter((p) => p.panel === view && (!counts || p.id in counts));
      // Each shown program drew as the app's did: its draw records and instances are the app's exactly. Without the
      // app's side no count exists to equal, and drawn means draws above 0.
      const drew = (p: P) => p.state === 'running' &&
        (counts ? p.draws === counts[p.id].draws && p.instances === counts[p.id].instances : p.draws > 0);
      // The arcs' pixels are counted inside the page, in the same task as each frame of the module:
      // right after the module's animation callback has drawn, the canvas is copied into a 2D canvas
      // (a WebGPU canvas keeps its texture only until the end of that task). A screenshot from the
      // test process has no tie to a frame, and may sit between presents when it lands. The count is
      // printed, and the test needs it above 0 only: above 0 means that the arcs' colors are visible.
      // The wait ends when every shown program drew as the app's did, the arcs are visible and the
      // two bad programs are refused, or when the arcs leave "running", or at the frame cap, which is
      // only a guard against a hang.
      const probe = document.createElement('canvas');
      const pg = probe.getContext('2d', { willReadFrequently: true })!;
      const count = () => {
        probe.width = canvas.width;   // the module sizes the canvas after its first frames
        probe.height = canvas.height;
        pg.clearRect(0, 0, probe.width, probe.height);
        pg.drawImage(canvas, 0, 0);
        const d = pg.getImageData(0, 0, probe.width, probe.height).data;
        let n = 0;
        for (let i = 0; i < d.length; i += 4)
          if (d[i + 1] > 150 && d[i + 2] > 150 && d[i + 1] + d[i + 2] > d[i] + 200) n++;
        return n;
      };
      let since = -1, largest = 0, largestFrame = -1, stopped = '', ticks = 0;
      const frames = () => Number(m.caliperStats?.frames ?? 0);
      const afterFrame = () => {
        const arcs = of('tower_arcs');
        if (arcs?.state === 'running') {
          if (since < 0) since = frames();
          if (frames() >= since + 1) {
            const n = count();
            if (n > largest) { largest = n; largestFrame = frames(); }
          }
        } else if (since >= 0 && !stopped) stopped = `${arcs?.state} ${arcs?.code}`;
      };
      const original = window.requestAnimationFrame.bind(window);
      let hooked = true;
      window.requestAnimationFrame = (cb: FrameRequestCallback) => original((t) => { cb(t); if (hooked) afterFrame(); });
      const ready = () => shown().some((p) => p.id === 'tower_arcs') && shown().every(drew) && largest > 0 &&
        of('broken_pattern')?.state === 'refused' && of('wrong_pin')?.state === 'refused';
      for (; ticks < 6000 && !stopped && !ready(); ticks++) await new Promise((ok) => original(() => ok(null)));
      hooked = false;
      window.requestAnimationFrame = original;
      return { list: list(), shown: shown(), state: m.caliperStats?.state ?? '', errors: m.caliperStats?.gfxErrors ?? '',
        largest, largestFrame, stopped, ticks, frame: frames(), since };
    }, { base: `${site.origin}/`, src: url, view: 'tower', counts });
    console.log(`[${info.project.name}] live programs: ${JSON.stringify(programs.list.map((p) =>
      [p.id, p.panel, p.state, p.code, `frames ${p.frames}`, `draws ${p.draws}`, `instances ${p.instances}`]))}`);
    const of = (id: string) => programs.list.find((p) => p.id === id);
    Object.assign(metrics, { arcPixels: programs.largest, frame: programs.largestFrame, since: programs.since,
      ticks: programs.ticks, programs: Object.fromEntries(programs.shown.map((p) => [p.id, { draws: { browser: p.draws,
        app: counts?.[p.id]?.draws ?? null }, instances: { browser: p.instances, app: counts?.[p.id]?.instances ?? null } }])) });
    console.log(`[${info.project.name}] live tower: largest count ${programs.largest} at module frame ` +
      `${programs.largestFrame} (arcs running from frame ${programs.since}, ended at frame ${programs.frame}, ` +
      `${programs.ticks} animation frames)`);
    const why = programs.stopped ? `the arcs stopped with "${programs.stopped}" after ${programs.frame - programs.since} frames`
      : of('tower_arcs')?.state === 'running' ? `the wait ended after ${programs.ticks} animation frames while the arcs ran`
        : 'the arcs never ran';
    expect(programs.shown.map((p) => p.id), `the programs of the view "tower" (${why})`).toContain('tower_arcs');
    for (const p of programs.shown) {
      const a = counts?.[p.id];
      console.log(`[${info.project.name}] live draws ${p.id}: browser draws ${p.draws} instances ${p.instances}, ` +
        `app ${a ? `draws ${a.draws} instances ${a.instances}` : 'none'}`);
      if (a) {
        expect({ draws: p.draws, instances: p.instances },
          `${p.id}: draws ${p.draws} in the browser, ${a.draws} in the app; instances ${p.instances} in the browser, ${a.instances} in the app (${why})`)
          .toEqual({ draws: a.draws, instances: a.instances });
      } else {
        // Without the app's side the live path has no app value: drawn means draws above 0.
        expect(p.draws, `${p.id}: draws ${p.draws}, instances ${p.instances}, with no app side (${why})`).toBeGreaterThan(0);
      }
    }
    expect(of('tower_arcs')?.state === 'running' || programs.stopped !== '', `tower_arcs: ${of('tower_arcs')?.message}`).toBe(true);
    expect(of('head_pattern')?.code ?? '', 'head_pattern: no refusal').toBe('');
    expect(of('broken_pattern')?.code).toBe('program.browser_refused');
    expect(of('broken_pattern')?.where).toBe('draw.passes[0]');
    expect(of('wrong_pin')?.code).toBe('piece.hash_mismatch');
    expect(programs.errors, 'WebGPU reported no error').toBe('');
    const png = await page.locator('#live').screenshot();
    fs.writeFileSync(shotPath(info, 'parity-live-tower'), png);
    if (CAPTURES) {
      fs.mkdirSync(CAPTURES, { recursive: true });
      fs.writeFileSync(path.join(CAPTURES, `parity-live-tower-${info.project.name}.png`), png);
    }
    expect(programs.largest, `the arcs' colors are visible in the scene view (${why})`).toBeGreaterThan(0);
    // On a software adapter the frame time is the time from the submit until the work is done (no
    // timestamps), which records a program.draw_over_time warning while the arcs keep running.
    const later = await page.evaluate(() => {
      const m = (window as unknown as { liveViews: { caliperStats?: Record<string, string>; _caliper_views_destroy(): void } }).liveViews;
      const list = JSON.parse(m.caliperStats?.programs ?? '[]') as { id: string; state: string; code: string; warning_code?: string }[];
      m._caliper_views_destroy();
      return list.find((p) => p.id === 'tower_arcs');
    });
    console.log(`[${info.project.name}] live tower_arcs at the end: ${later?.state} ${later?.warning_code ?? ''}`);
    expect(later?.state).toBe('running');
    expect(later?.code ?? '').toBe('');
    if (later?.warning_code) expect(later.warning_code).toBe('program.draw_over_time');
  } finally {
    site.close();
    proc.kill();
    await recordParityMetrics(info, 'live', metrics);
  }
});

// The scene comparison (tests/draw_parity/scene_parity.h). caliper_scene_parity_app drew the scene
// fixtures of the scene rows (tests/scene/primitive_fixtures.h and "through-pieces") through the app's
// scene view, whose shapes the library pieces draw, on Metal into <fixture>/scene. Here the module
// draws each fixture through its own scene view on WebGPU, and the test compares the first frame of
// each: the picture and the pieces' IDs under the rules above, where a pixel without a piece's ID (the
// ground, or a shape that the built-in draw keeps) counts as an edge pixel; the counts of the shapes of
// that frame; the program of each pick id; and the hit of a pick at each of the app's points. The
// position that the hit takes from the depth is printed and recorded beside the app's, not gated. The
// fixtures are those that the app's scene/report.txt lists as drawn, and the picks are those of the
// app's files, exactly. A pick gives the hit of the pieces' IDs unless the pick pass of the built-in draw found a
// nearer one, by the depth of each target at its texel, so the depth decides between a piece's shape
// and a shape that keeps the built-in draw (the nodes of "edges" at the ends of its edges).
const SCENE = path.join(FIXTURE, 'scene');
const SCENE_SIZE = 256;

interface SceneFacts {
  frame: number; draw: string; pieces: number;
  programs: Record<string, string>; translucent: number[]; states: Record<string, string>;
  picks: { at: [number, number]; hit?: string; result?: number; position?: number[]; depth?: number }[];
}
interface SceneRun { report: string; facts: string; color: string; ids: string }

// Runs the module's side of the scene comparison for each config, one after the other, in one module
// made with `moduleConfig`; waits on what the module publishes each frame, never on a fixed time.
async function sceneRuns(page: import('@playwright/test').Page, origin: string, configs: object[],
  moduleConfig: Record<string, string>): Promise<{ runs: SceneRun[]; errors: string; adapter: string; why: string }> {
  return page.evaluate(async ({ base, configs, moduleConfig }) => {
    type M = { caliperStats?: Record<string, string>; caliperSceneParity?: { facts: string; color: Uint8Array; ids: Uint8Array };
               _caliper_views_scene_parity(config: number): number; _caliper_views_destroy(): void;
               _free(p: number): void; stringToNewUTF8(s: string): number };
    const { preloadCaliperViews } = await import(base + 'caliper-views-loader.js');
    const { factory, wasm } = await preloadCaliperViews(base);
    const canvas = document.createElement('canvas');
    canvas.style.width = '64px';
    canvas.style.height = '64px';
    document.body.append(canvas);
    const m: M = await factory({
      canvas, caliperConfig: { src: '', ...moduleConfig },
      instantiateWasm: (imports: WebAssembly.Imports, receive: (i: WebAssembly.Instance, m: WebAssembly.Module) => void) => {
        WebAssembly.instantiate(wasm as WebAssembly.Module, imports).then((i) => receive(i, wasm));
        return {};
      },
      print: () => {}, printErr: () => {},
    });
    const until = async (f: () => boolean) => {
      for (let i = 0; i < 6000 && !f(); i++) await new Promise((ok) => requestAnimationFrame(() => ok(null)));
      return f();
    };
    const base64 = (b: Uint8Array) => {
      let s = '';
      for (let i = 0; i < b.length; i += 0x8000) s += String.fromCharCode(...b.subarray(i, i + 0x8000));
      return btoa(s);
    };
    const out = { runs: [] as SceneRun[], errors: '', adapter: '', why: '' };
    if (!(await until(() => Number(m.caliperStats?.gfxReady) === 1))) {
      out.why = `no layer: ${JSON.stringify(m.caliperStats ?? {})}`;
      return out;
    }
    for (const config of configs) {
      const q = m.stringToNewUTF8(JSON.stringify(config));
      const started = m._caliper_views_scene_parity(q);
      m._free(q);
      if (started) await until(() => !!m.caliperStats?.sceneParity);
      const r = m.caliperSceneParity;
      out.runs.push({ report: m.caliperStats?.sceneParity ?? 'fail no report', facts: r?.facts ?? '{}',
        color: r ? base64(r.color) : '', ids: r ? base64(r.ids) : '' });
    }
    out.errors = m.caliperStats?.gfxErrors ?? '';
    out.adapter = m.caliperStats?.featureLevel ?? '';
    m._caliper_views_destroy();
    canvas.remove();
    return out;
  }, { base: `${origin}/`, configs, moduleConfig });
}

test('the browser module draws the scene fixtures with the library pieces as the app does, with the same counts and picks', { tag: '@nightly' }, async ({ page }, info) => {
  if (!fs.existsSync(path.join(SCENE, 'report.txt'))) {
    appSideMissing(info, !fs.existsSync(SCENE) ? 'needs the scene side of caliper_scene_parity_app in CALIPER_DRAW_PARITY_DIR/scene'
      : fs.existsSync(path.join(SCENE, 'skipped.txt'))
        ? `the app's side skipped: ${fs.readFileSync(path.join(SCENE, 'skipped.txt'), 'utf8').trim()}` : `no report.txt in ${SCENE}`);
  }
  test.setTimeout(300_000);
  // The fixtures: the app's report.txt has one line for each fixture that it tried, `drawn <name>: frame <n>, <n> shapes
  // by pieces, <n> picks` or `failed <name>: <why>`. Each must be drawn, with its files and the picks of its line.
  const report = fs.readFileSync(path.join(SCENE, 'report.txt'), 'utf8').split('\n').filter((l) => l.trim());
  const failed = report.filter((l) => !l.startsWith('drawn '));
  expect(failed, 'the fixtures that the app failed to draw').toEqual([]);
  const appPicks = Object.fromEntries(report.map((l) => {
    const m = /^drawn (\S+): .*, (\d+) picks$/.exec(l);
    expect(m, `the app's report line "${l}"`).not.toBeNull();
    return [m![1], Number(m![2])];
  }));
  const names = fs.readdirSync(SCENE).filter((f) => f.endsWith('.json')).map((f) => f.slice(0, -5)).sort();
  expect(names, 'the fixtures with the files of the app').toEqual(Object.keys(appPicks).sort());
  expect(names.length, 'the fixtures that the app drew (report.txt)').toBeGreaterThan(0);
  const app: Record<string, SceneFacts> = {};
  for (const n of names) {
    app[n] = JSON.parse(fs.readFileSync(path.join(SCENE, `${n}.json`), 'utf8')) as SceneFacts;
    expect(app[n].picks.length, `${n}: the picks of the app's file, as its report line counts them`).toBe(appPicks[n]);
  }
  const total = Object.values(appPicks).reduce((sum, n) => sum + n, 0);
  expect(total, 'the picks that the app\'s fixtures hold').toBeGreaterThan(0);
  const metrics: { fixtures: Record<string, unknown>; shapes?: unknown; picks?: unknown } = { fixtures: {} };
  const site = await serve(WEB, (name) => (FILES.includes(name.slice(1)) ? path.join(WASM, name.slice(1)) : null));
  try {
    await page.goto(`${site.origin}/test/blank.html`);
    const got = await sceneRuns(page, site.origin, names.map((n) => ({ fixture: n, points: app[n].picks.map((p) => p.at) })), {});
    expect(got.why, 'the module started').toBe('');
    console.log(`[${info.project.name}] scene comparison on a ${got.adapter} device`);
    expect(got.errors, 'WebGPU reported no error').toBe('');
    const size = SCENE_SIZE;
    // The interior pixels of each shape's piece, by the primitive of its program, across the fixtures.
    const shapes: Record<string, { interior: number; maxDeltaE: number; edgeDiffer: number }> = {};
    let asked = 0, agreed = 0, positionGap = 0;
    for (let i = 0; i < names.length; i++) {
      const name = names[i];
      const run = got.runs[i];
      const a = app[name];
      expect.soft(run.report, `${name}: the module's report`).toMatch(/^ok /);
      const web = JSON.parse(run.facts) as SceneFacts;
      // The counts of the same frame.
      expect.soft(web.frame, `${name}: the frame of the facts`).toBe(a.frame);
      expect.soft(web.draw, name).toBe('pieces');
      expect.soft({ pieces: web.pieces }, `${name}: the shapes of frame ${a.frame}`)
        .toEqual({ pieces: a.pieces });
      expect.soft(web.programs, `${name}: the program of each pick id`).toEqual(a.programs);
      expect.soft(web.translucent, `${name}: the translucent programs`).toEqual(a.translucent);
      expect.soft(web.states, `${name}: the state of each piece's runtime after the frame`).toEqual(a.states);
      // The pictures and the IDs of the pieces.
      const webColor = new Uint8Array(Buffer.from(run.color, 'base64'));
      const webIdBytes = Buffer.from(run.ids, 'base64');
      expect(webColor.length, name).toBe(size * size * 4);
      expect(webIdBytes.length, name).toBe(size * size * 8);
      const webIds = new Uint32Array(webIdBytes.buffer, webIdBytes.byteOffset, size * size * 2);
      const appColor = new Uint8Array(fs.readFileSync(path.join(SCENE, `${name}.color`)));
      const appIdBytes = fs.readFileSync(path.join(SCENE, `${name}.id`));
      const appIds = new Uint32Array(appIdBytes.buffer, appIdBytes.byteOffset, size * size * 2);
      const c = compare(size, appColor, appIds, webColor, webIds, new Uint8Array(size * size), true, new Set(a.translucent));
      // Each piece drew: its pick id covers pixels in both pictures. The largest difference of the pixels with a piece's
      // ID between the pictures is reported, not gated.
      const covered = (ids: Uint32Array) => {
        const n = new Map<number, number>();
        for (let p = 0; p < size * size; p++) if (ids[2 * p]) n.set(ids[2 * p], (n.get(ids[2 * p]) ?? 0) + 1);
        return n;
      };
      const appCovered = covered(appIds), webCovered = covered(webIds);
      const empty = Object.entries(a.programs).filter(([id]) => !appCovered.get(Number(id))).map(([, program]) => program);
      let coverGap = 0;
      for (const id of Object.keys(a.programs))
        coverGap = Math.max(coverGap, Math.abs((appCovered.get(Number(id)) ?? 0) - (webCovered.get(Number(id)) ?? 0)));
      // By shape: an interior pixel's largest ΔE*ab, and the differing edge pixels of a piece's ID.
      const shapeOf = (p: number) => (a.programs[String(appIds[2 * p])] ?? 'none').split('#').pop() ?? 'none';
      for (let p = 0; p < size * size; p++) {
        if (appIds[2 * p] === 0) continue;
        const key = shapeOf(p);
        const s = (shapes[key] ??= { interior: 0, maxDeltaE: 0, edgeDiffer: 0 });
        if (c.kind[p] === 2) s.edgeDiffer++;
        else if (c.kind[p] === 0) { s.interior++; s.maxDeltaE = Math.max(s.maxDeltaE, pixelDeltaE(appColor, 4 * p, webColor, 4 * p)); }
      }
      const side = new Uint8Array(size * 3 * size * 4);
      for (let y = 0; y < size; y++) {
        side.set(appColor.subarray(y * size * 4, (y + 1) * size * 4), (y * 3 * size) * 4);
        side.set(webColor.subarray(y * size * 4, (y + 1) * size * 4), (y * 3 * size + size) * 4);
        side.set(c.diff.subarray(y * size * 4, (y + 1) * size * 4), (y * 3 * size + 2 * size) * 4);
      }
      const png = encodePng(size * 3, size, side);
      fs.writeFileSync(shotPath(info, `scene-parity-${name}`), png);
      if (CAPTURES) {
        fs.mkdirSync(CAPTURES, { recursive: true });
        fs.writeFileSync(path.join(CAPTURES, `scene-parity-${name}-${info.project.name}.png`), png);
      }
      // The picks at the app's points.
      expect.soft(web.picks?.length, `${name}: the picks`).toBe(a.picks.length);
      let first = '', gapHere = 0, gapAt = '', agreedHere = 0;
      for (let k = 0; k < a.picks.length; k++) {
        const ap = a.picks[k], wp = web.picks?.[k] ?? { at: ap.at };
        asked++;
        const same = ap.hit === wp.hit && ap.result === wp.result;
        const text = `at (${ap.at}): app ${ap.hit ?? `result ${ap.result}`}, browser ${wp.hit ?? `result ${wp.result}`}`;
        if (same) { agreed++; agreedHere++; }
        else if (!first) first = text;
        if (same && ap.position && wp.position)
          for (let j = 0; j < 3; j++) {
            const g = Math.abs(ap.position[j] - wp.position[j]);
            if (g > gapHere) {
              gapHere = g;
              gapAt = `${ap.hit} at (${ap.at}): app ${ap.position} from depth ${ap.depth}, browser ${wp.position} from depth ${wp.depth}`;
            }
          }
        positionGap = Math.max(positionGap, gapHere);
      }
      metrics.fixtures[name] = { ...figures(c), coverGap, picks: { app: a.picks.length, browser: web.picks?.length ?? 0,
        agreed: agreedHere, positionGap: gapHere } };
      console.log(`[${info.project.name}] scene ${name}: frame ${web.frame}, ${web.pieces} shapes by pieces; interior ${c.interior}, edge ${c.edge} (${c.edgeOver} over the rule, ` +
        `${c.edgeDiffer} of those on neither side; ${c.beneath} of them under a translucent piece, where a shape beneath ` +
        `has an edge), largest interior ΔE*ab ${c.color.maxDeltaE.toFixed(3)} (${c.color.over} over ${DELTA_E_JND}), ` +
        `another alpha ${c.color.alphaUnequal}, differing edge pixels ${(100 * c.differShare).toFixed(3)} % of the image ` +
        `(reported), other IDs ${c.idMismatch}, largest difference of a piece's ID pixels ${coverGap} (reported); picks ` +
        `${agreedHere} of ${a.picks.length} agree` +
        (first ? `, first other: ${first}` : '') +
        (gapAt ? `, largest gap of a picked position ${gapHere.toExponential(3)} (${gapAt}, reported)` : ''));
      expect.soft(empty, `${name}: the pieces that drew no pixel with their ID (the app's state of each: ${JSON.stringify(a.states)})`).toEqual([]);
      expect.soft(c.color.over, `${name}: interior pixels over the color rule: ${c.color.describe()}`).toBe(0);
      expect.soft(c.color.alphaUnequal, `${name}: interior pixels with another alpha: ${c.color.describe()}`).toBe(0);
      expect.soft(c.idMismatch, `${name}: interior pixels with another ID`).toBe(0);
      expect.soft(first, `${name}: every pick gives the app's hit`).toBe('');
    }
    for (const [key, s] of Object.entries(shapes).sort())
      console.log(`[${info.project.name}] scene shape ${key}: ${s.interior} interior pixels, largest ΔE*ab ` +
        `${s.maxDeltaE.toFixed(3)}, ${s.edgeDiffer} differing edge pixels`);
    metrics.shapes = shapes;
    metrics.picks = { total, asked, agreed, positionGap };
    console.log(`[${info.project.name}] scene picks: ${agreed} of ${asked} give the app's hit; largest gap of a picked ` +
      `position ${positionGap.toExponential(3)} (reported)`);
    expect(asked, 'the picks asked: those of the app\'s fixtures').toBe(total);
    expect(agreed, 'the picks that give the app\'s hit').toBe(total);
    expect(Object.keys(shapes).sort(), 'the shapes that pieces drew')
      .toEqual(expect.arrayContaining(['arrows', 'boxes', 'camera', 'image', 'lines', 'mesh', 'points']));
  } finally {
    site.close();
    await recordParityMetrics(info, 'scene', metrics);
  }
});
