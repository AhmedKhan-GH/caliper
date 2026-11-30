// UI piece tests and app-versus-browser pixel parity (tests/ui_parity/ui_parity_app.cpp).
//
// Group 1 (Standalone Browser UI Piece Tests):
//   Runs in web.yml without needing native Metal fixtures.
//   - canvas2d: verifies clean fallback state ("WebGPU unavailable"), zero page errors,
//     and zero WASM asset fetches.
//   - swiftshader / webgpu: mounts a healthy Luau UI piece in blueprint.html via mockApp(),
//     clicks its button, verifies local state updates with zero outbound write commands, and
//     tests type error, step-limit infinite loop, and memory-bomb refusals rendering
//     Sternbild statusError (#ff664d) error cards.
//
// Group 2 (App-versus-Browser UI Piece Parity Check):
//   Reads CALIPER_UI_PARITY_DIR (default cmake-build-release/tests/ui_parity/out) produced by
//   caliper_ui_parity_app on Metal. Skips on canvas2d; calls appSideMissing() when the native
//   report is absent (failing under CALIPER_REQUIRE_PARITY_APP=1 in CI). Serves the exact
//   serialized blueprints and panel.data payloads from report.json, captures healthy_before,
//   clicks the button center, captures healthy_after, opens the faulting blueprint, captures
//   error_card, and verifies layout, state transitions, error metadata, and 100% interior
//   pixel agreement (ΔE*ab <= 2.3 and equal alpha) with Canvas 2D header text boxes masked.

import { test, expect, type Page } from '@playwright/test';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import {
  PIECE_UI_TYPE_ERROR,
  PROGRAM_UI_OVER_MEMORY,
  PROGRAM_UI_OVER_STEPS,
  PROGRAM_UI_OVER_TIME,
} from '../src/codes.gen.js';
import { f64, mockApp, openBlueprint, ready, settled, VIEWS_FILES, type Json, type MockApp } from './blueprint-mock.js';
import { ColorStats, DELTA_E_JND, pixelDeltaE, sameColor } from './color.js';
import { appSideMissing, recordParityMetrics, REPO, shotPath } from './util.js';

const WASM = process.env.CALIPER_WASM_DIR ?? path.join(REPO, 'python', 'caliper', '_web');
const APP = process.env.CALIPER_UI_PARITY_DIR ?? path.join(REPO, 'cmake-build-release', 'tests', 'ui_parity', 'out');
const CAPTURES = process.env.CALIPER_DRAW_PARITY_CAPTURES ?? '';
const WAIT_MS = 90_000;
const PAGE_BAR_H = 50;
const PAGE_TEXT_MASK_PAD = 1;

let parityMetrics: Record<string, unknown> | null = null;
test.afterEach(async ({}, info) => {
  if (parityMetrics) await recordParityMetrics(info, 'ui', parityMetrics);
  parityMetrics = null;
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
  for (let y = 0; y < height; y++) {
    Buffer.from(rgba.buffer, rgba.byteOffset + y * width * 4, width * 4).copy(raw, y * (width * 4 + 1) + 1);
  }
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk('IHDR', head),
    chunk('IDAT', zlib.deflateSync(raw)),
    chunk('IEND', Buffer.alloc(0)),
  ]);
}

interface TextBox { s: string; x: number; y: number; w: number; h: number }
interface UiStats {
  id: string;
  state: string;
  code: string;
  message: string;
  line: number;
  frames: number;
  stepsUsed: number;
  memoryBytes: number;
  widgetsDrawn: number;
  plotPointsDrawn: number;
  canvasPrimitivesDrawn: number;
  commandsQueued?: number;
  errorCard: boolean;
  stateValues: Record<string, unknown>;
  pickValue?: Record<string, unknown> | null;
  selections?: Record<string, Record<string, unknown>>;
  widgets: { kind: string; label: string; rect: [number, number, number, number] }[];
}
interface UiComposite {
  rgba: string;
  width: number;
  height: number;
  texts: TextBox[];
  state: Json;
  uiStats: Record<string, UiStats>;
  frame: number;
}

const STANDALONE_HEALTHY_SCRIPT = `--!strict

local overlay_mode: number = 2

local function draw(ctx: UiContext): ()
    local raw_gain: any = state.get("gain")
    local gain: number = if type(raw_gain) == "number" then raw_gain else 1.5
    local raw_show: any = state.get("show_baseline")
    local show_baseline: boolean = if type(raw_show) == "boolean" then raw_show else true
    local raw_clicks: any = state.get("boost_clicks")
    local clicks: number = if type(raw_clicks) == "number" then raw_clicks else 0

    ui.text("Standalone UI Piece")
    ui.text_muted(string.format("%.0f x %.0f px", ctx.width, ctx.height))

    local next_gain, gain_changed = ui.slider("Gain", gain, 0.1, 4.0)
    if gain_changed then
        gain = next_gain
        state.set("gain", gain)
    end

    ui.row(function(): ()
        local next_show, show_changed = ui.checkbox("Show baseline", show_baseline)
        if show_changed then
            show_baseline = next_show
            state.set("show_baseline", show_baseline)
        end

        if ui.button("Boost +0.5") then
            gain = math.min(4.0, gain + 0.5)
            clicks = clicks + 1
            state.set("gain", gain)
            state.set("boost_clicks", clicks)
        end
    end)

    local next_mode, mode_changed = ui.segmented("Overlay", overlay_mode, { "Line", "Band" })
    if mode_changed then
        overlay_mode = next_mode
    end

    ui.progress_bar(gain / 4.0, string.format("Gain %.0f%%", (gain / 4.0) * 100.0))

    local s = sources.series("raw")
    local xs: { number } = {}
    local ys: { number } = {}
    if s ~= nil then
        xs = s.x
        for i = 1, #s.y do
            table.insert(ys, s.y[i] * gain)
        end
    end

    ui.text_mono(string.format("gain=%.2f  boosts=%d", gain, clicks))

    local strip = canvas.reserve("viridis_strip", 256, 20)
    local sx0 = math.floor(strip.x)
    local sy0 = math.floor(strip.y)
    for i = 0, 15 do
        canvas.rect_filled(sx0 + i * 16, sy0, 16, 20, theme.colormap("viridis", i / 15))
    end
    canvas.rect(sx0, sy0, 256, 20, theme.rule, 1.0)

    if plot.begin("Signal", { height = 220, x_label = "step", y_label = "value" }) then
        plot.hline("zero", 0.0, { color = theme.rule })
        if overlay_mode == 2 and #xs > 0 then
            plot.shaded("envelope", xs, ys, 0.0, { fill_color = theme.accent, fill_alpha = 0.18 })
        end
        plot.line("scaled", xs, ys, { color = theme.accent, line_weight = 2.0 })
        plot.finish()
    end
end

return {
    draw = draw,
}
`;

function standaloneUiMock(
  instrumentId: string,
  panelId: string,
  title: string,
  source: string,
  states: Record<string, unknown> = { gain: 1.5, show_baseline: true, boost_clicks: 0 },
  withSeries = true,
): MockApp {
  const xs: number[] = [];
  const ys: number[] = [];
  for (let i = 0; i < 64; i++) {
    const t = i * 0.25;
    xs.push(i);
    ys.push(Math.sin(t) + 0.3 * Math.cos(t * 2.8));
  }
  const blueprint: Json = {
    caliper_blueprint: 4,
    instrument: { title },
    panel: [{ id: panelId, primitive: 'ui', title }],
    layout: panelId,
  };
  const series = withSeries ? { raw: { x: f64(xs), y: f64(ys) } } : {};
  const panelData = ready(panelId, 'ui', {
    series,
    states,
    step: null,
    ui_piece: {
      id: `${panelId}_prog`,
      title,
      piece: {
        name: `${panelId}_piece`,
        version: 1,
        from: 'inline',
        hash: 'sha256:' + '0'.repeat(64),
      },
      state: 'ready',
      error: null,
      frame_ms: 16.0,
      params: {},
      source,
    },
  });
  return {
    blueprints: { [instrumentId]: blueprint },
    data: { [instrumentId]: { [panelId]: panelData } },
    requests: [],
  };
}

/** Installs the synchronous requestAnimationFrame WebGPU canvas capture hook on `page`. */
async function installCaptureHook(page: Page): Promise<void> {
  await page.addInitScript(() => {
    const w = window as any;
    w.caliperTextLog = [];
    w.__uiParity = {
      armed: false,
      minFrames: 1,
      expectErrorCard: null as boolean | null,
      expectClicks: null as number | null,
      snaps: new Map<string, HTMLCanvasElement>(),
      accepted: new Map<string, any>(),
      seenFrames: new Map<string, number>(),
      result: null as any,
      arm: null as any,
      compose: null as any,
    };

    const parseUiStats = (stats: any): any | null => {
      const raw = stats?.ui;
      try {
        if (typeof raw === 'string' && raw) return JSON.parse(raw);
        if (raw && typeof raw === 'object') return raw;
        return null;
      } catch {
        return null;
      }
    };

    w.__uiParity.arm = (opts: { minFrames: number; expectErrorCard: boolean | null; expectClicks: number | null }) => {
      const p = w.__uiParity;
      p.snaps.clear();
      p.accepted.clear();
      p.seenFrames.clear();
      p.result = null;
      p.minFrames = opts.minFrames;
      p.expectErrorCard = opts.expectErrorCard;
      p.expectClicks = opts.expectClicks;
      const mounts = w.caliperBlueprint?.uiPieces?.mounts as Map<string, any> | undefined;
      if (mounts) {
        for (const m of mounts.values()) {
          const ui = parseUiStats(m.handle?.stats);
          p.seenFrames.set(m.panel, Number(ui?.frames ?? 0));
        }
      }
      p.armed = true;
    };

    const original = window.requestAnimationFrame.bind(window);
    const cancel = window.cancelAnimationFrame.bind(window);
    let last = 0;
    let lastBatch = -1;
    let frame = 0;
    let check: HTMLCanvasElement | null = null;
    let cg: CanvasRenderingContext2D | null = null;

    const snapshotMounts = () => {
      const p = w.__uiParity;
      const mounts = w.caliperBlueprint?.uiPieces?.mounts as Map<string, any> | undefined;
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
        const ui = parseUiStats(m.handle?.stats);
        if (!ui) continue;
        const prevFrames = p.seenFrames.get(m.panel) ?? 0;
        const curFrames = Number(ui.frames ?? 0);
        if (curFrames <= prevFrames || curFrames < p.minFrames) continue;
        if (p.expectErrorCard !== null && Boolean(ui.errorCard) !== p.expectErrorCard) continue;
        if (p.expectClicks !== null && Number(ui.stateValues?.boost_clicks) !== p.expectClicks) continue;
        // Verify WebGPU swapchain surface texture is present in this rAF task.
        cg.clearRect(0, 0, 1, 1);
        cg.drawImage(mc, 0, 0, 1, 1, 0, 0, 1, 1);
        if (cg.getImageData(0, 0, 1, 1).data[3] !== 255) continue;

        let snap = p.snaps.get(m.panel) as HTMLCanvasElement | undefined;
        if (!snap) snap = document.createElement('canvas');
        if (snap.width !== mc.width || snap.height !== mc.height) {
          snap.width = mc.width;
          snap.height = mc.height;
        }
        const pg = snap.getContext('2d', { willReadFrequently: true })!;
        pg.clearRect(0, 0, snap.width, snap.height);
        pg.drawImage(mc, 0, 0);
        p.snaps.set(m.panel, snap);
        p.accepted.set(m.panel, ui);
      }
    };

    const allReady = () => {
      const p = w.__uiParity;
      const mounts = w.caliperBlueprint?.uiPieces?.mounts as Map<string, any> | undefined;
      if (!mounts || mounts.size === 0) return false;
      for (const m of mounts.values()) {
        const mc = m.handle?.canvas as HTMLCanvasElement | undefined;
        if (!mc || m.box.style.display === 'none') continue;
        if (!p.snaps.has(m.panel)) return false;
      }
      return w.caliperTextLog.length > 0;
    };

    w.__uiParity.compose = () => {
      const p = w.__uiParity;
      const area = document.getElementById('area')!.getBoundingClientRect();
      const d = window.devicePixelRatio || 1;
      const c = document.createElement('canvas');
      c.width = Math.round(area.width * d);
      c.height = Math.round(area.height * d);
      const g = c.getContext('2d', { willReadFrequently: true })!;
      g.drawImage(document.getElementById('canvas') as HTMLCanvasElement, 0, 0);
      const mounts = w.caliperBlueprint?.uiPieces?.mounts as Map<string, any> | undefined;
      if (mounts) {
        for (const m of mounts.values()) {
          const mc = m.handle?.canvas as HTMLCanvasElement | undefined;
          if (!mc || m.box.style.display === 'none') continue;
          const snap = p.snaps.get(m.panel) as HTMLCanvasElement | undefined;
          const r = mc.getBoundingClientRect();
          g.drawImage(
            snap ?? mc,
            Math.round((r.left - area.left) * d),
            Math.round((r.top - area.top) * d),
            Math.round(r.width * d),
            Math.round(r.height * d),
          );
        }
      }
      const px = g.getImageData(0, 0, c.width, c.height).data;
      let bin = '';
      for (let i = 0; i < px.length; i += 0x8000) bin += String.fromCharCode(...px.subarray(i, i + 0x8000));
      return {
        rgba: btoa(bin),
        width: c.width,
        height: c.height,
        texts: [...w.caliperTextLog],
        state: w.caliperBlueprint.debugState(),
        uiStats: Object.fromEntries(p.accepted),
        frame,
      };
    };

    const finish = (t: number) => {
      last = 0;
      frame++;
      const p = w.__uiParity;
      if (!p.armed) return;
      snapshotMounts();
      if (!allReady()) {
        last = original(finish);
        lastBatch = t;
        return;
      }
      p.armed = false;
      p.result = p.compose();
    };

    window.requestAnimationFrame = (cb: FrameRequestCallback) => original((t) => {
      cb(t);
      if (!w.__uiParity.armed) return;
      snapshotMounts();
      if (last && lastBatch === t) cancel(last);
      else if (last) return;
      last = original(finish);
      lastBatch = t;
    });
  });
}

async function waitUiStats(
  page: Page,
  panelId: string,
  opts: { minFrames: number; expectErrorCard?: boolean; expectCodes?: string[]; expectClicks?: number },
  consoleLines: string[],
): Promise<UiStats> {
  try {
    await page.waitForFunction(
      ([panelId, opts]) => {
        const s = (window as any).caliperBlueprint?.debugState();
        const ui = s?.uiPieces?.[panelId as string]?.stats;
        if (!ui) return false;
        const o = opts as { minFrames: number; expectErrorCard?: boolean; expectCodes?: string[]; expectClicks?: number };
        if (Number(ui.frames ?? 0) < o.minFrames) return false;
        if (o.expectErrorCard !== undefined && Boolean(ui.errorCard) !== o.expectErrorCard) return false;
        if (o.expectCodes !== undefined && !o.expectCodes.includes(ui.code)) return false;
        if (o.expectClicks !== undefined && Number(ui.stateValues?.boost_clicks) !== o.expectClicks) return false;
        return true;
      },
      [panelId, opts] as const,
      { timeout: WAIT_MS, polling: 100 },
    );
  } catch (e) {
    const diag = await page.evaluate(() => (window as any).caliperBlueprint?.debugState?.() ?? null).catch(() => null);
    throw new Error(`${e}; state=${JSON.stringify(diag)?.slice(0, 3000)}; console=${consoleLines.slice(-20).join(' | ')}`);
  }
  return page.evaluate((panelId) => (window as any).caliperBlueprint.debugState().uiPieces[panelId].stats as UiStats, panelId);
}

async function captureComposite(
  page: Page,
  opts: { minFrames: number; expectErrorCard: boolean | null; expectClicks: number | null },
  consoleLines: string[],
): Promise<UiComposite> {
  await page.evaluate((opts) => {
    const w = window as any;
    w.caliperBlueprint.stop();
    w.__uiParity.result = null;
    w.caliperTextLog.length = 0;
    w.caliperBlueprint.redraw();
    requestAnimationFrame(() => w.__uiParity.arm(opts));
  }, opts);
  try {
    await page.waitForFunction(() => (window as any).__uiParity.result !== null, null, { timeout: WAIT_MS, polling: 100 });
  } catch (e) {
    const diag = await page.evaluate(() => (window as any).caliperBlueprint?.debugState?.() ?? null).catch(() => null);
    throw new Error(`${e}; state=${JSON.stringify(diag)?.slice(0, 3000)}; console=${consoleLines.slice(-20).join(' | ')}`);
  }
  return page.evaluate(() => (window as any).__uiParity.result as UiComposite);
}

interface Counts { area: number; interior: number; edge: number; edgeDiffer: number; masked: number; color: ColorStats }
interface Comparison extends Counts { differShare: number; diff: Uint8Array }

function comparePictures(w: number, h: number, app: Uint8Array, web: Uint8Array, mask: Uint8Array): Comparison {
  const c: Comparison = {
    area: 0, interior: 0, edge: 0, edgeDiffer: 0, masked: 0,
    color: new ColorStats(), differShare: 0, diff: new Uint8Array(w * h * 4),
  };
  const flat = (a: Uint8Array, x: number, y: number) => {
    const p = 4 * (y * w + x);
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        const nx = x + dx, ny = y + dy;
        if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
        if (!sameColor(a, p, a, 4 * (ny * w + nx))) return false;
      }
    }
    return true;
  };
  const tookSide = (a: Uint8Array, b: Uint8Array, x: number, y: number) => {
    const p = 4 * (y * w + x);
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        const nx = x + dx, ny = y + dy;
        if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
        if (sameColor(a, p, b, 4 * (ny * w + nx))) return true;
      }
    }
    return false;
  };
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const p = y * w + x, o = 4 * p;
      c.diff[o + 3] = 255;
      c.area++;
      if (mask[p]) {
        c.masked++;
        c.diff[o + 2] = 90;
        continue;
      }
      const e = pixelDeltaE(app, o, web, o);
      const same = e <= DELTA_E_JND && app[o + 3] === web[o + 3];
      if (!(flat(app, x, y) && flat(web, x, y))) {
        c.edge++;
        const differs = !same && !(tookSide(web, app, x, y) || tookSide(app, web, x, y));
        if (differs) {
          c.edgeDiffer++;
          c.diff[o] = 255;
          c.diff[o + 1] = 220;
        } else {
          c.diff[o] = c.diff[o + 1] = c.diff[o + 2] = same ? 40 : 110;
        }
        continue;
      }
      c.interior++;
      c.color.add(app, web, o, x, y, e);
      if (!same) c.diff[o] = 255;
      else c.diff[o] = c.diff[o + 1] = c.diff[o + 2] = Math.min(255, Math.round(e * 40));
    }
  }
  c.differShare = c.edgeDiffer / (w * h);
  return c;
}

// ============================================================================
// Group 1: Standalone Browser UI Piece Tests
// ============================================================================

test.describe('standalone browser UI pieces', () => {
  test('canvas2d fallback renders WebGPU unavailable notice without errors or WASM fetches', async ({ page }, info) => {
    test.skip(info.project.name !== 'canvas2d', 'Canvas 2D fallback test runs only on canvas2d');
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });

    const mock = standaloneUiMock('ui_canvas2d', 'explorer', 'Signal Explorer', STANDALONE_HEALTHY_SCRIPT);
    await mockApp(page, mock, WASM);
    await page.setViewportSize({ width: 800, height: 600 });
    await openBlueprint(page, 'ui_canvas2d');

    await page.waitForFunction(() => {
      const s = (window as any).caliperBlueprint?.debugState();
      return s?.panels?.[0]?.state === 'WebGPU unavailable';
    }, null, { timeout: 15_000 });
    const state = await settled(page, 1);

    expect(state.panels[0].state).toBe('WebGPU unavailable');
    expect(mock.requests.some((r) => r.name.startsWith('GET caliper-views'))).toBe(false);
    expect(errors).toEqual([]);
  });

  test('healthy UI piece mounts, handles click locally, and issues zero write commands', async ({ page }, info) => {
    test.skip(info.project.name === 'canvas2d', 'UI pieces draw with WebGPU');
    if (!VIEWS_FILES.every((f) => fs.existsSync(path.join(WASM, f)))) {
      appSideMissing(info, `needs the WebAssembly views in ${WASM}`);
    }
    test.setTimeout(120_000);

    const pageErrors: string[] = [];
    const consoleLines: string[] = [];
    page.on('pageerror', (e) => pageErrors.push(e.message));
    page.on('console', (m) => consoleLines.push(`[${m.type()}] ${m.text()}`));

    const mock = standaloneUiMock('ui_standalone', 'explorer', 'Signal Explorer', STANDALONE_HEALTHY_SCRIPT);
    await mockApp(page, mock, WASM);
    await page.setViewportSize({ width: 800, height: 600 });
    await openBlueprint(page, 'ui_standalone');

    const before = await waitUiStats(page, 'explorer', { minFrames: 3, expectErrorCard: false }, consoleLines);
    expect(before.state).toBe('ready');
    expect(before.errorCard).toBe(false);
    expect(before.canvasPrimitivesDrawn).toBeGreaterThan(0);
    expect(before.stateValues.gain).toBe(1.5);
    expect(before.stateValues.boost_clicks).toBe(0);

    const btn = before.widgets.find((w) => w.kind === 'button' && w.label === 'Boost +0.5');
    expect(btn, 'Boost +0.5 button widget reported').toBeDefined();

    const box = await page.evaluate(() => {
      const canvas = (window as any).caliperBlueprint.uiPieces.canvasOf('explorer') as HTMLCanvasElement;
      const r = canvas.getBoundingClientRect();
      return { left: r.left, top: r.top };
    });
    const clickX = box.left + btn!.rect[0] + btn!.rect[2] * 0.5;
    const clickY = box.top + btn!.rect[1] + btn!.rect[3] * 0.5;
    await page.mouse.click(clickX, clickY, { delay: 40 });
    await page.mouse.move(1, 1);

    const after = await waitUiStats(page, 'explorer', { minFrames: before.frames + 1, expectErrorCard: false, expectClicks: 1 }, consoleLines);
    expect(after.canvasPrimitivesDrawn).toBeGreaterThan(0);
    expect(after.stateValues.boost_clicks).toBe(1);
    expect(after.stateValues.gain).toBe(2);

    const allowed = mock.requests.every((r) =>
      r.name === 'blueprint.get' || r.name === 'panel.data' || r.name.startsWith('GET caliper-views'),
    );
    expect(allowed, `unexpected write commands: ${JSON.stringify(mock.requests.map((r) => r.name))}`).toBe(true);
    expect(pageErrors).toEqual([]);
  });

  test('sandbox and static check refusals render Sternbild statusError cards cleanly', async ({ page }, info) => {
    test.skip(info.project.name === 'canvas2d', 'UI pieces draw with WebGPU');
    if (!VIEWS_FILES.every((f) => fs.existsSync(path.join(WASM, f)))) {
      appSideMissing(info, `needs the WebAssembly views in ${WASM}`);
    }
    test.setTimeout(180_000);

    await installCaptureHook(page);
    const pageErrors: string[] = [];
    const consoleLines: string[] = [];
    page.on('pageerror', (e) => pageErrors.push(e.message));
    page.on('console', (m) => consoleLines.push(`[${m.type()}] ${m.text()}`));

    const cases: { id: string; codes: string[]; source: string }[] = [
      {
        id: 'err_type',
        codes: [PIECE_UI_TYPE_ERROR],
        source: '--!strict\nlocal function draw(_ctx: UiContext): ()\n    local bad: number = "oops"\n    ui.text(tostring(bad))\nend\nreturn { draw = draw }\n',
      },
      {
        id: 'err_steps',
        // On a contended hosted runner, OS thread preemption during the busy loop can trip
        // the 16 ms monotonic frame watchdog before reaching 100,000 steps; both codes prove
        // the execution-budget sandbox interrupted the infinite loop and recovered cleanly.
        codes: [PROGRAM_UI_OVER_STEPS, PROGRAM_UI_OVER_TIME],
        source: '--!strict\nlocal function draw(_ctx: UiContext): ()\n    while true do end\nend\nreturn { draw = draw }\n',
      },
      {
        id: 'err_memory',
        codes: [PROGRAM_UI_OVER_MEMORY],
        source: '--!strict\nlocal function draw(_ctx: UiContext): ()\n    local _big = buffer.create(9 * 1024 * 1024)\nend\nreturn { draw = draw }\n',
      },
    ];

    const blueprints: Record<string, Json> = {};
    const data: Record<string, Record<string, Json>> = {};
    for (const c of cases) {
      const m = standaloneUiMock(c.id, 'panel', `Error ${c.id}`, c.source, {}, false);
      blueprints[c.id] = m.blueprints[c.id];
      data[c.id] = m.data[c.id];
    }
    const mock: MockApp = { blueprints, data, requests: [] };
    await mockApp(page, mock, WASM);
    await page.setViewportSize({ width: 800, height: 600 });

    for (const c of cases) {
      await openBlueprint(page, c.id);
      const stats = await waitUiStats(page, 'panel', { minFrames: 1, expectErrorCard: true, expectCodes: c.codes }, consoleLines);
      expect(stats.errorCard, `${c.id}: errorCard`).toBe(true);
      expect(c.codes, `${c.id}: error code`).toContain(stats.code);

      const shot = await captureComposite(page, { minFrames: stats.frames + 1, expectErrorCard: true, expectClicks: null }, consoleLines);
      const px = new Uint8Array(Buffer.from(shot.rgba, 'base64'));
      // Sternbild statusError is #ff664d = (255, 102, 77).
      let errorPixels = 0;
      for (let i = 0; i < px.length; i += 4) {
        if (Math.abs(px[i] - 0xff) <= 4 && Math.abs(px[i + 1] - 0x66) <= 4 && Math.abs(px[i + 2] - 0x4d) <= 4) {
          errorPixels++;
        }
      }
      expect(errorPixels, `${c.id}: expected Sternbild statusError (#ff664d) pixels on error card`).toBeGreaterThan(200);
    }
    expect(pageErrors).toEqual([]);
  });

  test('sources.tensor/table/resource, cross-panel picks.select, and cmd.run stay local with zero write commands', async ({ page }, info) => {
    test.skip(info.project.name === 'canvas2d', 'UI pieces draw with WebGPU');
    if (!VIEWS_FILES.every((f) => fs.existsSync(path.join(WASM, f)))) {
      appSideMissing(info, `needs the WebAssembly views in ${WASM}`);
    }
    test.setTimeout(120_000);

    const pageErrors: string[] = [];
    const consoleLines: string[] = [];
    page.on('pageerror', (e) => pageErrors.push(e.message));
    page.on('console', (m) => consoleLines.push(`[${m.type()}] ${m.text()}`));

    const inspectorScript = `--!strict
local function draw(ctx: UiContext): ()
    if not ctx.viewer_only then
        error("expected viewer_only in browser")
    end
    local w = sources.tensor("weights")
    if w == nil or #w.shape ~= 2 or w.shape[1] ~= 2 or w.shape[2] ~= 2 or w.values[4] ~= 4.0 then
        error("unexpected tensor data")
    end
    local tb = sources.table("metrics")
    if tb == nil or #tb.columns ~= 2 or #tb.rows ~= 2 or tb.rows[2][1] ~= "val" or tb.rows[2][2] ~= 0.5 then
        error("unexpected table data")
    end
    local r = sources.resource("scores")
    if r == nil or r.step ~= 12 or r.count ~= 2 or r.values[1].score ~= 0.75 then
        error("unexpected resource data")
    end

    ui.text_mono(string.format("tensor=%dx%d table=%d res=%d", w.shape[1], w.shape[2], #tb.rows, r.count))
    if ui.button("Pick and Run", 140, 26) then
        picks.select({ index = 5, value = 0.75, fields = { score = 0.75 } })
        cmd.run("run.pause", { op = "pause" })
    end
end
return { draw = draw }
`;

    const followerScript = `--!strict
local function draw(_ctx: UiContext): ()
    local sel = picks.selection("inspector")
    local idx: number? = if sel ~= nil then sel.index else nil
    local score_state = state.get("selected_score")
    local score_num = if type(score_state) == "number" then tonumber(score_state) else nil
    if idx ~= nil and idx == 5 and score_num ~= nil then
        ui.text_mono(string.format("picked=%d score=%.2f", idx, score_num))
    else
        ui.text_muted("waiting for pick")
    end
end
return { draw = draw }
`;

    const blueprint: Json = {
      caliper_blueprint: 4,
      instrument: { title: 'UI Sources and Picks' },
      panel: [
        {
          id: 'inspector',
          primitive: 'ui',
          title: 'Inspector',
          options: { select: { state: 'selected_score', field: 'score' } },
        },
        { id: 'follower', primitive: 'ui', title: 'Follower' },
      ],
      layout: { split: 'horizontal', ratio: 0.5, children: ['inspector', 'follower'] },
    };

    const inspectorData = ready('inspector', 'ui', {
      series: {},
      tensors: {
        weights: { shape: [2, 2], dtype: 'f32', values: f64([1.0, 2.0, 3.0, 4.0]), truncated: false },
      },
      tables: {
        metrics: { columns: ['split', 'loss'], rows: [['train', 1.25], ['val', 0.5]], total_rows: 2, truncated: false },
      },
      states: { selected_score: 0 },
      step: 12,
      ui_piece: {
        id: 'inspector_prog',
        title: 'Inspector',
        piece: { name: 'inspector_piece', version: 1, from: 'inline', hash: 'sha256:' + '1'.repeat(64) },
        state: 'ready',
        error: null,
        frame_ms: 16.0,
        params: {},
        source: inspectorScript,
        resources: {
          scores: {
            step: 12,
            count: 2,
            stride: 8,
            width: 0,
            height: 0,
            fields: ['id', 'score'],
            values: [{ id: 5, score: 0.75 }, { id: 8, score: 0.25 }],
            truncated: false,
          },
        },
        selections: {},
      },
    });

    const followerData = ready('follower', 'ui', {
      series: {},
      tensors: {},
      tables: {},
      states: { selected_score: 0 },
      step: 12,
      ui_piece: {
        id: 'follower_prog',
        title: 'Follower',
        piece: { name: 'follower_piece', version: 1, from: 'inline', hash: 'sha256:' + '2'.repeat(64) },
        state: 'ready',
        error: null,
        frame_ms: 16.0,
        params: {},
        source: followerScript,
        resources: {},
        selections: {},
      },
    });

    const mock: MockApp = {
      blueprints: { ui_sources_picks: blueprint },
      data: { ui_sources_picks: { inspector: inspectorData, follower: followerData } },
      requests: [],
    };
    await mockApp(page, mock, WASM);
    await page.setViewportSize({ width: 900, height: 500 });
    await openBlueprint(page, 'ui_sources_picks');

    const inspBefore = await waitUiStats(page, 'inspector', { minFrames: 3, expectErrorCard: false }, consoleLines);
    const folBefore = await waitUiStats(page, 'follower', { minFrames: 3, expectErrorCard: false }, consoleLines);
    expect(inspBefore.errorCard).toBe(false);
    expect(folBefore.errorCard).toBe(false);
    expect(inspBefore.commandsQueued ?? 0).toBe(0);

    const btn = inspBefore.widgets.find((w) => w.kind === 'button' && w.label === 'Pick and Run');
    expect(btn, 'Pick and Run button reported').toBeDefined();

    const box = await page.evaluate(() => {
      const canvas = (window as any).caliperBlueprint.uiPieces.canvasOf('inspector') as HTMLCanvasElement;
      const r = canvas.getBoundingClientRect();
      return { left: r.left, top: r.top };
    });
    await page.mouse.click(box.left + btn!.rect[0] + btn!.rect[2] * 0.5, box.top + btn!.rect[1] + btn!.rect[3] * 0.5, { delay: 40 });
    await page.mouse.move(1, 1);

    await page.waitForFunction(() => {
      const s = (window as any).caliperBlueprint?.debugState();
      return s?.localState?.selected_score === 0.75 &&
        s?.uiPieces?.inspector?.stats?.pickValue?.index === 5 &&
        s?.uiPieces?.follower?.stats?.selections?.inspector?.index === 5;
    }, null, { timeout: WAIT_MS, polling: 100 });

    const finalState = await page.evaluate(() => (window as any).caliperBlueprint.debugState());
    expect(finalState.localState.selected_score).toBe(0.75);
    expect(finalState.uiPieces.inspector.stats.errorCard).toBe(false);
    expect(finalState.uiPieces.inspector.stats.commandsQueued).toBe(0);
    expect(finalState.uiPieces.inspector.stats.pickValue.index).toBe(5);
    expect(finalState.uiPieces.follower.stats.errorCard).toBe(false);
    expect(finalState.uiPieces.follower.stats.selections.inspector.index).toBe(5);

    const allowed = mock.requests.every((r) =>
      r.name === 'blueprint.get' || r.name === 'panel.data' || r.name.startsWith('GET caliper-views'),
    );
    expect(allowed, `unexpected write commands: ${JSON.stringify(mock.requests.map((r) => r.name))}`).toBe(true);
    expect(pageErrors).toEqual([]);
  });
});

// ============================================================================
// Group 2: App-versus-Browser UI Piece Parity Check
// ============================================================================

test.describe('app-versus-browser UI piece parity', () => {
  test('healthy before/after click and error card match native Metal app pixels', async ({ page }, info) => {
    test.skip(info.project.name === 'canvas2d', 'UI pieces draw with WebGPU, which the canvas2d project disables');
    if (!VIEWS_FILES.every((f) => fs.existsSync(path.join(WASM, f)))) {
      appSideMissing(info, `needs the WebAssembly views in ${WASM}`);
    }
    const skippedPath = path.join(APP, 'skipped.txt');
    const reportPath = path.join(APP, 'app', 'report.json');
    if (fs.existsSync(skippedPath) || !fs.existsSync(reportPath)) {
      const why = fs.existsSync(skippedPath)
        ? fs.readFileSync(skippedPath, 'utf8').trim()
        : `no app side in ${APP}`;
      appSideMissing(info, why);
    }

    test.setTimeout(240_000);
    const rep = JSON.parse(fs.readFileSync(reportPath, 'utf8')) as Json;
    const W = Number(rep.width);
    const H = Number(rep.height);
    parityMetrics = { width: W, height: H, stages: {} };

    const appBefore = new Uint8Array(fs.readFileSync(path.join(APP, 'app', 'healthy_before.rgba')));
    const appAfter = new Uint8Array(fs.readFileSync(path.join(APP, 'app', 'healthy_after.rgba')));
    const appError = new Uint8Array(fs.readFileSync(path.join(APP, 'app', 'error_card.rgba')));
    expect(appBefore.length).toBe(W * H * 4);
    expect(appAfter.length).toBe(W * H * 4);
    expect(appError.length).toBe(W * H * 4);

    const mock: MockApp = {
      blueprints: {
        ui_parity_healthy: rep.blueprint_healthy,
        ui_parity_error: rep.blueprint_error,
      },
      data: {
        ui_parity_healthy: { explorer: rep.panel_data_healthy },
        ui_parity_error: { broken: rep.panel_data_error },
      },
      requests: [],
    };

    await installCaptureHook(page);
    const pageErrors: string[] = [];
    const consoleLines: string[] = [];
    page.on('pageerror', (e) => pageErrors.push(e.message));
    page.on('console', (m) => consoleLines.push(`[${m.type()}] ${m.text()}`));

    await mockApp(page, mock, WASM);
    await page.setViewportSize({ width: W, height: H + PAGE_BAR_H });

    const writeShot = (name: string, png: Buffer) => {
      fs.writeFileSync(shotPath(info, name), png);
      if (CAPTURES) {
        fs.mkdirSync(CAPTURES, { recursive: true });
        fs.writeFileSync(path.join(CAPTURES, `${name}.png`), png);
      }
    };

    const runStageComparison = (
      stageName: string,
      shotName: string,
      appPx: Uint8Array,
      shot: UiComposite,
    ) => {
      const webPx = new Uint8Array(Buffer.from(shot.rgba, 'base64'));
      expect([shot.width, shot.height]).toEqual([W, H]);
      expect(webPx.length).toBe(W * H * 4);

      const mask = new Uint8Array(W * H);
      for (const t of shot.texts) {
        for (let y = Math.max(0, Math.floor(t.y) - PAGE_TEXT_MASK_PAD); y < Math.min(H, Math.ceil(t.y + t.h) + PAGE_TEXT_MASK_PAD); y++) {
          for (let x = Math.max(0, Math.floor(t.x) - PAGE_TEXT_MASK_PAD); x < Math.min(W, Math.ceil(t.x + t.w) + PAGE_TEXT_MASK_PAD); x++) {
            mask[y * W + x] = 1;
          }
        }
      }

      const c = comparePictures(W, H, appPx, webPx, mask);
      const side = new Uint8Array(W * 3 * H * 4);
      for (let y = 0; y < H; y++) {
        side.set(appPx.subarray(y * W * 4, (y + 1) * W * 4), y * 3 * W * 4);
        side.set(webPx.subarray(y * W * 4, (y + 1) * W * 4), (y * 3 * W + W) * 4);
        side.set(c.diff.subarray(y * W * 4, (y + 1) * W * 4), (y * 3 * W + 2 * W) * 4);
      }
      writeShot(shotName, encodePng(3 * W, H, side));

      const share = (v: number) => Math.round(v * 1e6) / 1e6;
      (parityMetrics!.stages as Record<string, unknown>)[stageName] = {
        interior: c.interior,
        edge: c.edge,
        edgeDiffer: c.edgeDiffer,
        differShare: share(c.differShare),
        masked: c.masked,
        strings: shot.texts.length,
        frame: shot.frame,
        color: c.color.summary(),
      };
      console.log(
        `[${info.project.name}] ui parity: interior ${stageName} ${c.interior} px, over ΔE*ab ${DELTA_E_JND} ${c.color.over} ` +
        `(largest ${c.color.maxDeltaE.toFixed(3)}), another alpha ${c.color.alphaUnequal}; edge ${c.edge} px, ` +
        `neither side ${c.edgeDiffer} (${(100 * c.differShare).toFixed(3)} %); text masked ${c.masked} px`,
      );
      expect(c.color.over, `${stageName}: ${c.color.describe()}`).toBe(0);
      expect(c.color.alphaUnequal, `${stageName}: ${c.color.describe()}`).toBe(0);
    };

    // ---- Stage 1: healthy_before ----
    await openBlueprint(page, 'ui_parity_healthy');
    const uiBefore = await waitUiStats(page, 'explorer', { minFrames: 3, expectErrorCard: false }, consoleLines);
    const shotBefore = await captureComposite(page, {
      minFrames: Math.max(4, uiBefore.frames + 1),
      expectErrorCard: false,
      expectClicks: Number(rep.states_before.boost_clicks),
    }, consoleLines);

    // Verify exact panel layout rectangles and before-click state values.
    const repPanel = (rep.panels as Json[])[0];
    const pagePanel = shotBefore.state.panels.find((p: Json) => p.id === repPanel.id);
    expect(pagePanel, `panel ${repPanel.id} present`).toBeDefined();
    expect(pagePanel.rect).toEqual(repPanel.rect);
    expect(shotBefore.uiStats.explorer.canvasPrimitivesDrawn).toBeGreaterThan(0);
    expect(shotBefore.uiStats.explorer.stateValues).toEqual(rep.states_before);

    // Verify widget bounding boxes (browser content-local shifted by panel content origin == native area coords).
    const contentOrigin = repPanel.content as { x: number; y: number };
    const browserWidgets = shotBefore.uiStats.explorer.widgets.map((w) => ({
      kind: w.kind,
      label: w.label,
      rect: [
        Math.round(w.rect[0] + contentOrigin.x),
        Math.round(w.rect[1] + contentOrigin.y),
        Math.round(w.rect[2]),
        Math.round(w.rect[3]),
      ],
    }));
    const appWidgets = (rep.widgets as Json[]).map((w) => ({
      kind: w.kind,
      label: w.label,
      rect: (w.rect as number[]).map((v) => Math.round(v)),
    }));
    expect(browserWidgets).toEqual(appWidgets);

    runStageComparison('healthy_before', 'parity-ui-healthy-before', appBefore, shotBefore);

    // ---- Stage 2: click "Boost +0.5" -> healthy_after ----
    const areaBox = await page.evaluate(() => {
      const r = document.getElementById('area')!.getBoundingClientRect();
      return { left: r.left, top: r.top, width: r.width, height: r.height };
    });
    expect([Math.round(areaBox.width), Math.round(areaBox.height)]).toEqual([W, H]);

    const clickX = areaBox.left + Number(rep.button_click.x);
    const clickY = areaBox.top + Number(rep.button_click.y);
    await page.mouse.click(clickX, clickY, { delay: 40 });
    await page.mouse.move(1, 1);

    const uiAfter = await waitUiStats(page, 'explorer', {
      minFrames: shotBefore.uiStats.explorer.frames + 2,
      expectErrorCard: false,
      expectClicks: Number(rep.states_after.boost_clicks),
    }, consoleLines);
    const shotAfter = await captureComposite(page, {
      minFrames: uiAfter.frames + 2,
      expectErrorCard: false,
      expectClicks: Number(rep.states_after.boost_clicks),
    }, consoleLines);

    expect(shotAfter.uiStats.explorer.canvasPrimitivesDrawn).toBeGreaterThan(0);
    expect(shotAfter.uiStats.explorer.stateValues).toEqual(rep.states_after);
    runStageComparison('healthy_after', 'parity-ui-healthy-after', appAfter, shotAfter);

    // ---- Stage 3: faulting piece -> error_card ----
    await openBlueprint(page, 'ui_parity_error');
    const uiErr = await waitUiStats(page, 'broken', {
      minFrames: 2,
      expectErrorCard: true,
      expectCodes: [String(rep.error.code)],
    }, consoleLines);
    const shotErr = await captureComposite(page, {
      minFrames: uiErr.frames + 1,
      expectErrorCard: true,
      expectClicks: null,
    }, consoleLines);

    const repErrPanel = (rep.panels_error as Json[])[0];
    const pageErrPanel = shotErr.state.panels.find((p: Json) => p.id === repErrPanel.id);
    expect(pageErrPanel, `panel ${repErrPanel.id} present`).toBeDefined();
    expect(pageErrPanel.rect).toEqual(repErrPanel.rect);
    expect(shotErr.uiStats.broken.errorCard).toBe(true);
    expect(shotErr.uiStats.broken.code).toBe(rep.error.code);
    expect(shotErr.uiStats.broken.line).toBe(rep.error.line);

    runStageComparison('error_card', 'parity-ui-error-card', appError, shotErr);

    // Viewer isolation: zero write commands sent to the mock server.
    expect(
      mock.requests.every((r) => r.name === 'blueprint.get' || r.name === 'panel.data' || r.name.startsWith('GET caliper-views')),
      `unexpected requests: ${JSON.stringify(mock.requests.map((r) => r.name))}`,
    ).toBe(true);
    expect(pageErrors).toEqual([]);
  });
});
