// Serve the product page and app-shaped snapshots. The WebAssembly views draw the canvas.

import type { Page } from '@playwright/test';
import fs from 'node:fs';
import path from 'node:path';
import { decodePng, REPO, WEB } from './util.js';

export const ORIGIN = 'http://127.0.0.1:7399';
export const TOKEN = 'viewer_token-0123456789abcdefghij';
export const WASM = process.env.CALIPER_WASM_DIR ?? path.join(REPO, 'python', 'caliper', '_web');
export const VIEWS_FILES = ['caliper-views-loader.js', 'caliper-views.js', 'caliper-views.wasm'];
export const PAGE_CANVAS = 'canvas';

export type Json = Record<string, any>;
export type Rect = { x: number; y: number; w: number; h: number };
type Envelope = Json | string;

export interface MockApp {
  snapshots: Record<string, Envelope | ((args: Json) => Envelope | Promise<Envelope>)>;
  requests: { name: string; args: Json; headers: Record<string, string> }[];
  instruments?: Record<string, string>;
  session?: boolean;
  beforeSnapshot?: (args: Json) => number | 'abort' | undefined;
}

export function snapshot(instrument: string, blueprint: Json | string, overrides: Json = {}): Json {
  const { frame, ...result } = overrides;
  return { id: 'api-1', ok: true, result: {
    instrument,
    open_in_app: true,
    blueprint_version: 'b1',
    frame_version: 'f1',
    blueprint: { text: typeof blueprint === 'string' ? blueprint : JSON.stringify(blueprint), pieces: [] },
    ...result,
    frame: frame === undefined && 'frame' in overrides ? undefined : {
      catalog_revision: 1, panels: [], states: {}, controls: {}, picks: {}, run: '',
      cursor: { step: 0, first: 0, latest: 0, live: true, playing: false, speed: 1 },
      kept_steps: [], resources: [], kept_values: [], run_state: null, progress: null,
      load: { state: 'ready', shaders: null }, notices: {},
      ...frame,
    },
  } };
}

export function f64(values: ArrayLike<number>, shape?: number[]): Json {
  const data = Buffer.alloc(values.length * 8);
  for (let i = 0; i < values.length; i++) data.writeDoubleLE(values[i], i * 8);
  return { dtype: 'f64', shape: shape ?? [values.length], base64: data.toString('base64') };
}

export function f32(values: ArrayLike<number>, shape?: number[]): Json {
  const data = Buffer.alloc(values.length * 4);
  for (let i = 0; i < values.length; i++) data.writeFloatLE(values[i], i * 4);
  return { dtype: 'f32', shape: shape ?? [values.length], base64: data.toString('base64') };
}

export function tensorSlot(slot: string, binding: string, tensor: Json, overrides: Json = {}): Json {
  const [source, column = ''] = binding.split('.');
  return { slot, binding, source, column, index: 0, kind: 'tensor', generation: 1,
    truncated: false, live_only: false, tensor, columns: [], values: null, ...overrides };
}

export function panelData(panel: string, primitive: string, slots: Json[] = [], overrides: Json = {}): Json {
  const sources = [...new Map(slots.map((slot) =>
    [slot.source, { source: slot.source, slot: slot.slot, state: 'ready', on_demand: false }])).values()];
  return { panel, primitive, slots, sources, entities: [], generation: 1, ...overrides };
}

/** A seeded pseudo-random sequence for repeatable captures. */
export function rng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state * 1664525 + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
}

export async function mockApp(page: Page, app: MockApp, assets = WASM): Promise<void> {
  const html = fs.readFileSync(path.join(WEB, 'dist', 'blueprint.html'), 'utf8');
  await page.route(`${ORIGIN}/**`, async (route) => {
    const req = route.request();
    const url = new URL(req.url());
    const headers = req.headers();
    const viewer = headers.authorization === `Bearer ${TOKEN}`;
    const reply = (status: number, body: Envelope) => route.fulfill({
      status, contentType: 'application/json', body: typeof body === 'string' ? body : JSON.stringify(body),
    });
    if (req.method() === 'GET' && url.pathname === '/v0/blueprint') {
      return route.fulfill({ status: 200, contentType: 'text/html; charset=utf-8', body: html, headers: {
        'Content-Security-Policy': "default-src 'none'; script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval'; " +
          "style-src 'unsafe-inline'; font-src data:; img-src data: blob:; connect-src 'self'; base-uri 'none'; " +
          "form-action 'none'; frame-ancestors 'none'",
      } });
    }
    const asset = /^\/v0\/blueprint\/([a-z-]+\.(?:js|wasm))$/.exec(url.pathname)?.[1];
    if (req.method() === 'GET' && asset && VIEWS_FILES.includes(asset)) {
      app.requests.push({ name: `GET ${asset}`, args: { token: url.searchParams.get('token') }, headers });
      if (url.searchParams.get('token') !== TOKEN) return reply(401, { error: 'the asset token is missing or wrong' });
      const file = path.join(assets, asset);
      if (!fs.existsSync(file)) return reply(404, { error: 'no such file' });
      return route.fulfill({ status: 200, contentType: asset.endsWith('.wasm') ? 'application/wasm' : 'text/javascript',
        body: fs.readFileSync(file) });
    }
    if (req.method() === 'POST' && url.pathname === '/v0/session') {
      if (!viewer) return reply(401, { error: 'the launch code is used or expired' });
      return reply(200, app.session ? { token: TOKEN, asset_token: TOKEN } : { origin: 'viewer' });
    }
    const name = /^\/v0\/commands\/([a-z._]+)$/.exec(url.pathname)?.[1];
    if (req.method() !== 'POST' || !name) return reply(404, { error: 'no such endpoint' });
    const args = JSON.parse(req.postData() ?? '{}') as Json;
    app.requests.push({ name, args, headers });
    if (!viewer) return reply(401, { error: 'the session token is missing or wrong' });
    if (name === 'instrument.list') {
      const instruments = Object.entries(app.instruments ?? {}).map(([id, title]) =>
        ({ id, title, path: `instruments/${id}`, updated_at: null }));
      return reply(200, { id: 'api-1', ok: true, result: { instruments } });
    }
    if (name === 'page.snapshot') {
      const failure = app.beforeSnapshot?.(args);
      if (failure === 'abort') return route.abort();
      if (failure) return reply(failure, { error: 'snapshot transport failure' });
      const response = app.snapshots[args.instrument ?? ''];
      if (response === undefined) {
        return reply(200, { id: 'api-1', ok: false,
          error: { code: 'instrument.not_found', message: 'No such instrument.', where: 'args.instrument' } });
      }
      return reply(200, typeof response === 'function' ? await response(args) : response);
    }
    return reply(403, { error: 'the viewer token opens only the blueprint page' });
  });
}

export async function openBlueprint(page: Page, instrument: string): Promise<void> {
  await page.addInitScript(() => {
    (globalThis as typeof globalThis & { __caliperTestUiClock: boolean }).__caliperTestUiClock = true;
  });
  await page.goto(`${ORIGIN}/v0/blueprint?token=${TOKEN}&instrument=${encodeURIComponent(instrument)}`);
}

export interface PageState {
  status: string;
  state: string | null;
  answer?: string;
  hasBlueprint?: boolean;
  instrument: string;
  title: string;
  openInApp?: boolean;
  banner: string;
  notOpen: boolean;
  layoutLocked?: boolean;
  panelCount?: number;
  sourceCount?: number;
  requests: number;
  disconnected: boolean;
  workspaceGeneration?: string;
  page: Json;
}

export const pageState = (page: Page): Promise<PageState> =>
  page.evaluate(() => (window as unknown as { caliperBlueprint: { debugState(): PageState } }).caliperBlueprint.debugState());

export async function settled(page: Page, panels: number): Promise<PageState> {
  await page.waitForFunction((count) => {
    const state = (window as unknown as { caliperBlueprint?: { debugState(): PageState } }).caliperBlueprint?.debugState();
    const layout = state?.page.layout;
    if (!layout || !state?.page.panels) return false;
    const shown = layout.filter((leaf: Json) => !leaf.control);
    return shown.length === count && shown.every(({ id }: Json) => {
      const phase = state.page.panels[id]?.phase;
      return phase === 1 || phase === 2;
    });
  }, panels, { timeout: 15_000 });
  await page.evaluate(() => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  return pageState(page);
}

export async function clickCanvas(page: Page, { x, y, w, h }: Rect): Promise<void> {
  await page.locator(PAGE_CANVAS).click({ position: { x: x + w / 2, y: y + h / 2 } });
}

export async function canvasPixels(page: Page): Promise<ReturnType<typeof decodePng>> {
  return decodePng(await page.locator(PAGE_CANVAS).screenshot({ scale: 'css' }));
}

export function columnSlot(slot: string, binding: string, type: string, values: unknown[], index = 0): Json {
  const [source, column] = binding.split('.');
  return { slot, index, binding, source, column, kind: 'column', generation: 1, truncated: false, live_only: false,
    columns: [{ name: column, type }], values };
}

export function tableSlot(source: string, columns: Json[], values: unknown[][]): Json {
  return { slot: 'rows', index: 0, binding: source, source, column: '', kind: 'table', generation: 1,
    truncated: false, live_only: false, columns, values };
}

export function shownPanels({ page }: PageState): Json[] {
  return (page.layout ?? []).filter((leaf: Json) => !leaf.control).map(({ id }: Json) => ({ id, ...page.panels[id] }));
}

export function countColor(pixels: ReturnType<typeof decodePng>, rgb: readonly number[], area: Rect, tolerance = 3): number {
  let count = 0;
  for (let y = Math.max(0, Math.ceil(area.y)); y < Math.min(pixels.height, area.y + area.h); y++) {
    for (let x = Math.max(0, Math.ceil(area.x)); x < Math.min(pixels.width, area.x + area.w); x++) {
      const start = 4 * (y * pixels.width + x);
      if (rgb.every((value, i) => Math.abs(value - pixels.data[start + i]) <= tolerance)) count++;
    }
  }
  return count;
}
