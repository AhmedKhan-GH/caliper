// The module's instrument page (caliperConfig.feed "session") for the tests that compare it with the app:
// the app's own blueprint runtime, compiled into the WebAssembly views, draws an answer of page.snapshot that
// an app tool wrote, in a canvas whose instrument area (under the page bar and over the status bar) is the
// size that the app tool drew. The helpers serve the page and the module, apply the answer, size the canvas,
// read the page's facts, and compare the two pictures under the one color rule of color.ts.

import { expect, type Page } from '@playwright/test';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { ColorStats, DELTA_E_JND, pixelDeltaE, sameColor } from './color.js';
import { decodePng, REPO } from './util.js';

export type Json = Record<string, any>;

export const WASM = process.env.CALIPER_WASM_DIR ?? path.join(REPO, 'python', 'caliper', '_web');
export const MODULE_FILES = ['caliper-views.js', 'caliper-views.wasm'];
const ORIGIN = 'http://127.0.0.1:7398';

const PAGE = (instrument: string, w: number, h: number) => `<!doctype html><html><head><meta charset="utf-8"><title>Session Page</title>
<style>html,body{margin:0;background:#000}canvas{display:block;width:${w}px;height:${h}px}</style></head>
<body><canvas id="c" tabindex="0"></canvas><script type="module">
  const { default: create } = await import('/m/caliper-views.js');
  globalThis.M = await create({ canvas: document.getElementById('c'),
    caliperConfig: { feed: 'session', instrument: ${JSON.stringify(instrument)} },
    onReady() { globalThis.caliperReady = true; },
    onPageFailure(message) { queueMicrotask(() => { throw new Error(message); }); } });
</script></body></html>`;

/** Reports a page error even if it stops the frames that the test waits for. */
export async function withSessionPage(page: Page, run: () => Promise<void>, label?: string): Promise<void> {
  let onError!: (error: Error) => void;
  const failed = new Promise<never>((_, reject) => {
    onError = (error) => reject(label ? new Error(`${label}: ${error.message}`, { cause: error }) : error);
  });
  page.once('pageerror', onError);
  try {
    await Promise.race([run(), failed]);
  } finally {
    page.off('pageerror', onError);
  }
}

/** Opens the module page for `instrument`, served with the module's two files from WASM, in a canvas of `w` by `h`. */
export async function openSessionPage(page: Page, instrument: string, w = 400, h = 300): Promise<void> {
  await page.route(`${ORIGIN}/**`, async (route) => {
    const url = new URL(route.request().url());
    if (url.pathname === '/') return route.fulfill({ status: 200, contentType: 'text/html', body: PAGE(instrument, w, h) });
    const name = url.pathname.startsWith('/m/') ? path.basename(url.pathname) : '';
    if (!MODULE_FILES.includes(name)) return route.fulfill({ status: 404, body: '' });
    return route.fulfill({ status: 200, contentType: name.endsWith('.wasm') ? 'application/wasm' : 'text/javascript',
      body: fs.readFileSync(path.join(WASM, name)) });
  });
  await page.goto(`${ORIGIN}/`);
  await page.waitForFunction(() => (globalThis as any).caliperReady === true && Boolean((globalThis as any).M),
    null, { timeout: 0 });
}

/**
 * Applies one answer of page.snapshot, as JSON text; the page takes it. The text goes through the module's heap, as
 * the loader's applySnapshot() passes it: ccall puts a string argument on the module's stack, which a snapshot outgrows.
 */
export async function applySnapshot(page: Page, envelope: string): Promise<void> {
  const took = await page.evaluate((t) => {
    const M = (globalThis as any).M;
    const p = M.stringToNewUTF8(t);
    try {
      return M._caliper_views_page_apply(p);
    } finally {
      M._free(p);
    }
  }, envelope);
  expect(took, "the module page takes the app's answer").toBe(1);
}

/** The module page's own facts (Module.caliperStats.page). */
export async function pageStats(page: Page): Promise<Json> {
  return page.evaluate(() => JSON.parse(((globalThis as any).M.caliperStats ?? {}).page ?? '{}'));
}

/** Waits until the module has drawn `n` more frames. */
export async function moreFrames(page: Page, n: number): Promise<void> {
  const start = await page.evaluate(() => ((globalThis as any).M.caliperStats ?? {}).frames ?? 0);
  await page.waitForFunction(([s, k]) => (((globalThis as any).M.caliperStats ?? {}).frames ?? 0) >= s + k, [start, n],
    { timeout: 0 });
}

/** Sizes the canvas so that the instrument's area is `w` by `h`: the bars keep their heights. */
export async function sizeArea(page: Page, w: number, h: number): Promise<void> {
  await moreFrames(page, 2);
  const st = await pageStats(page);
  const box = await page.locator('#c').boundingBox();
  const bars = (box?.height ?? 0) - st.area[3];
  await page.evaluate(([cw, ch]) => {
    const c = document.getElementById('c') as HTMLCanvasElement;
    c.style.width = `${cw}px`;
    c.style.height = `${ch}px`;
  }, [w, h + bars]);
  await page.waitForFunction(([aw, ah]) => {
    const s = JSON.parse(((globalThis as any).M.caliperStats ?? {}).page ?? '{}');
    return s.area && s.area[2] === aw && s.area[3] === ah;
  }, [w, h], { timeout: 0 });
}

/** The instrument's area of the canvas, `w` by `h` RGBA8, top row first. */
export async function areaPixels(page: Page, w: number, h: number): Promise<Uint8Array> {
  const st = await pageStats(page);
  const shot = decodePng(await page.locator('#c').screenshot());
  const [ax, ay] = [Math.round(st.area[0]), Math.round(st.area[1])];
  const out = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) out.set(shot.data.subarray(((y + ay) * shot.width + ax) * 4, ((y + ay) * shot.width + ax + w) * 4), y * w * 4);
  return out;
}

type Draws = Record<string, { step: number; draws: number; instances: number }>;

/** Read the pixels and diagnostics from the same published draw. */
export async function capturePageFrame(page: Page, target: { draws: Draws } | { panel: string }, width: number, height: number) {
  const shot = await page.evaluate(({ target, width, height }) => new Promise<{ pixels: string; stats: Json }>((resolve, reject) => {
    const stats = (globalThis as any).M.caliperStats;
    const source = document.querySelector<HTMLCanvasElement>('#c')!;
    const copy = document.createElement('canvas');
    copy.width = width;
    copy.height = height;
    const ctx = copy.getContext('2d', { willReadFrequently: true })!;
    let last: Json = {}, previousFrame = -1, raw = stats.page as string;
    let previous = new Map<string, number>();
    const restore = () => Object.defineProperty(stats, 'page', { configurable: true, enumerable: true, writable: true, value: raw });
    const stopped = (detail: Json) => {
      restore();
      reject(new Error(`No published frame for ${JSON.stringify(target)}. Browser: ${JSON.stringify(detail)}`));
    };

    Object.defineProperty(stats, 'page', {
      configurable: true,
      enumerable: true,
      get: () => raw,
      set: (value: string) => {
        raw = value;
        last = JSON.parse(value);
        const frame = last.frames as number;
        if (frame === previousFrame) return;
        let matched: boolean;
        if ('panel' in target) {
          // A held draw reuses the picture but does not issue new widget or canvas calls.
          const piece = last.uiPieces?.[target.panel];
          if (piece?.stopped) return stopped(piece);
          matched = piece?.published || piece?.errorCard;
        } else {
          const programs = new Map<string, Json>((last.programs as Json[]).map((p) => [p.id, p]));
          const failed = Object.keys(target.draws).some((id) => {
            const state = programs.get(id)?.draw?.state;
            return state === 'refused' || state === 'stopped';
          });
          if (failed) return stopped(last.programs);
          const elapsed = frame - previousFrame;
          matched = previousFrame >= 0 && Object.entries(target.draws).every(([id, expected]) => {
            const current = programs.get(id);
            return current?.draw?.state === 'running' && current.draw.resource_step === expected.step &&
              current.draw.draws === expected.draws && current.draw.instances === expected.instances &&
              current.frames - (previous.get(id) ?? Infinity) === elapsed;
          });
          previous = new Map([...programs].map(([id, p]) => [id, p.frames]));
        }
        previousFrame = frame;
        if (!matched) return;

        const [x, y] = last.area.map(Math.round);
        ctx.clearRect(0, 0, width, height);
        ctx.drawImage(source, x, y, width, height, 0, 0, width, height);
        const rgba = ctx.getImageData(0, 0, width, height).data;
        if (rgba[3] !== 255) return;
        const chunks: string[] = [];
        for (let i = 0; i < rgba.length; i += 0x8000) chunks.push(String.fromCharCode(...rgba.subarray(i, i + 0x8000)));
        restore();
        resolve({ pixels: btoa(chunks.join('')), stats: last });
      },
    });
  }), { target, width, height });
  return { web: new Uint8Array(Buffer.from(shot.pixels, 'base64')), stats: shot.stats };
}

export function encodePng(width: number, height: number, rgba: Uint8Array): Buffer {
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

/** The app's picture, Caliper Web's and their difference, side by side. */
export function sideBySide(w: number, h: number, app: Uint8Array, web: Uint8Array, diff: Uint8Array): Buffer {
  const side = new Uint8Array(w * 3 * h * 4);
  for (let y = 0; y < h; y++) {
    side.set(app.subarray(y * w * 4, (y + 1) * w * 4), (y * 3 * w) * 4);
    side.set(web.subarray(y * w * 4, (y + 1) * w * 4), (y * 3 * w + w) * 4);
    side.set(diff.subarray(y * w * 4, (y + 1) * w * 4), (y * 3 * w + 2 * w) * 4);
  }
  return encodePng(3 * w, h, side);
}

export interface Counts { area: number; interior: number; edge: number; edgeDiffer: number; color: ColorStats }
const counts = (): Counts => ({ area: 0, interior: 0, edge: 0, edgeDiffer: 0, color: new ColorStats() });

/**
 * Compares the pictures, each pixel in the whole and in its region (region[p], an index into `names`): an
 * interior pixel, whose 3 by 3 neighborhood is one color in both, has the same color in both; an edge pixel
 * that differs and takes neither side is counted, not gated.
 */
export function comparePictures(w: number, h: number, app: Uint8Array, web: Uint8Array, region: Uint8Array, names: string[]) {
  const all = counts(), regions = names.map(counts), diff = new Uint8Array(w * h * 4);
  const flat = (a: Uint8Array, x: number, y: number) => {
    const p = 4 * (y * w + x);
    for (let dy = -1; dy <= 1; dy++)
      for (let dx = -1; dx <= 1; dx++) {
        const nx = x + dx, ny = y + dy;
        if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
        if (!sameColor(a, p, a, 4 * (ny * w + nx))) return false;
      }
    return true;
  };
  const tookSide = (a: Uint8Array, b: Uint8Array, x: number, y: number) => {
    const p = 4 * (y * w + x);
    for (let dy = -1; dy <= 1; dy++)
      for (let dx = -1; dx <= 1; dx++) {
        const nx = x + dx, ny = y + dy;
        if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
        if (sameColor(a, p, b, 4 * (ny * w + nx))) return true;
      }
    return false;
  };
  let identical = 0;
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const p = y * w + x, o = 4 * p, r = regions[region[p]];
      diff[o + 3] = 255;
      all.area++;
      r.area++;
      if (app[o] === web[o] && app[o + 1] === web[o + 1] && app[o + 2] === web[o + 2] && app[o + 3] === web[o + 3]) identical++;
      const e = pixelDeltaE(app, o, web, o);
      const same = e <= DELTA_E_JND && app[o + 3] === web[o + 3];
      if (!(flat(app, x, y) && flat(web, x, y))) {
        all.edge++;
        r.edge++;
        if (!same && !(tookSide(web, app, x, y) || tookSide(app, web, x, y))) {
          all.edgeDiffer++;
          r.edgeDiffer++;
          diff[o] = 255;
          diff[o + 1] = 220;
        } else diff[o] = diff[o + 1] = diff[o + 2] = same ? 40 : 110;
        continue;
      }
      all.interior++;
      r.interior++;
      all.color.add(app, web, o, x, y, e);
      r.color.add(app, web, o, x, y, e);
      if (!same) diff[o] = 255;
      else diff[o] = diff[o + 1] = diff[o + 2] = Math.min(255, Math.round(e * 40));
    }
  return { all, regions, diff, identical };
}

/** Paints each rectangle's pixels with its region's index; the rest is region 0. */
export function regionsOf(w: number, h: number, rects: { name: string; kind: string; rect: Json }[]) {
  const names = ['rest'], kinds = ['rest'], region = new Uint8Array(w * h);
  for (const { name, kind, rect: r } of rects) {
    const i = names.length;
    names.push(name);
    kinds.push(kind);
    for (let y = Math.max(0, Math.round(r.y)); y < Math.min(h, Math.round(r.y + r.h)); y++)
      for (let x = Math.max(0, Math.round(r.x)); x < Math.min(w, Math.round(r.x + r.w)); x++) region[y * w + x] = i;
  }
  return { names, kinds, region };
}

/** The figures of one comparison and the failures of its regions' interiors. */
export function summarize(c: ReturnType<typeof comparePictures>, names: string[], kinds: string[], w: number, h: number) {
  const share = (v: number) => Math.round(v * 1e6) / 1e6;
  const failed: string[] = [];
  const regions: Record<string, unknown> = {};
  c.regions.forEach((r, i) => {
    regions[names[i]] = { kind: kinds[i], area: r.area, interior: r.interior, edge: r.edge, edgeDiffer: r.edgeDiffer,
      differShare: share(r.area ? r.edgeDiffer / r.area : 0), color: r.color.summary() };
    if (r.color.over || r.color.alphaUnequal) failed.push(`${names[i]}: ${r.color.describe()}`);
  });
  const picture = { identical: share(c.identical / (w * h)), interior: c.all.interior, edge: c.all.edge,
    edgeDiffer: c.all.edgeDiffer, differShare: share(c.all.edgeDiffer / (w * h)), color: c.all.color.summary() };
  const line = `identical ${(100 * c.identical / (w * h)).toFixed(3)} % of the pixels; interior ${c.all.interior} px, over ΔE*ab ` +
    `${DELTA_E_JND} ${c.all.color.over} (largest ${c.all.color.maxDeltaE.toFixed(3)}), another alpha ${c.all.color.alphaUnequal}; ` +
    `edge ${c.all.edge} px, of which ${c.all.edgeDiffer} took neither side (reported)`;
  return { picture, regions, failed, line };
}
