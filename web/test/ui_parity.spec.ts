// UI piece tests and app-versus-browser pixel parity (tests/ui_parity/ui_parity_app.cpp).
//
// Group 1 (Standalone Browser UI Piece Tests):
//   Runs in web.yml without needing native Metal fixtures.
//   - canvas2d: verifies clean fallback state ("WebGPU unavailable"), zero page errors,
//     and zero WASM asset fetches.
//   - swiftshader / webgpu: mounts healthy Luau UI pieces in blueprint.html via mockApp(),
//     verifies clicks, Shift modifiers, canvas scroll-wheel ownership inside ui.scroll,
//     outside-canvas drag termination via pointer capture, 2-D vector surface hit-testing
//     and transformed local_pointer drag, ui.image, plot.heatmap /
//     plot.clicked / plot.drag_line_x / plot.plot_to_pixels / plot.draw_rect, local
//     state updates with zero outbound write commands, sliced execution with Stop and Restart,
//     and refusal cards (type error, memory-cap, invalid vector option, and canvas.reserve inside plot.begin).
//
// Group 2 (App-versus-Browser UI Piece Parity Check):
//   Reads CALIPER_UI_PARITY_DIR (default cmake-build-release/tests/ui_parity/out) produced by
//   caliper_ui_parity_app on Metal. Skips on canvas2d; calls appSideMissing() when the native
//   report is absent (failing under CALIPER_REQUIRE_PARITY_APP=1 in CI). Serves the exact
//   serialized blueprints and panel.data payloads from report.json, captures healthy_before,
//   healthy_after, error_card, interaction_before, interaction_after, vector_before, and
//   vector_after, and verifies layout, state transitions, error metadata, and 100% interior
//   pixel agreement (ΔE*ab <= 2.3 and equal alpha) with Canvas 2D header text boxes masked.

import { test, expect, type Page } from '@playwright/test';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import {
  PIECE_UI_TYPE_ERROR,
  PROGRAM_UI_ERROR,
  PROGRAM_UI_OVER_MEMORY,
} from '../src/codes.gen.js';
import { f64, mockApp, openBlueprint, ready, settled, VIEWS_FILES, type Json, type MockApp } from './blueprint-mock.js';
import { ColorStats, DELTA_E_JND, pixelDeltaE, sameColor } from './color.js';
import { appSideMissing, decodePng, recordParityMetrics, REPO, shotPath } from './util.js';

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
  memoryBytes: number;
  widgetsDrawn: number;
  sourcesBound: number;
  sourcesReady: number;
  plotPointsDrawn: number;
  canvasPrimitivesDrawn: number;
  commandsQueued?: number;
  frameMs?: number;
  slowFrame?: boolean;
  errorCard: boolean;
  partialFrame?: boolean;
  heldMark?: boolean;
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
  opts: {
    minFrames: number;
    expectState?: string;
    expectErrorCard?: boolean;
    expectCodes?: string[];
    expectClicks?: number;
    expectStates?: Record<string, unknown>;
  },
  consoleLines: string[],
): Promise<UiStats> {
  // A held panel can have completed frames but expose only the Stop button.
  const expectState = opts.expectState ?? (opts.expectErrorCard === false ? 'ready' : undefined);
  try {
    const match = await page.waitForFunction(
      ([panelId, opts]) => {
        const s = (window as any).caliperBlueprint?.debugState();
        const ui: UiStats | undefined = s?.uiPieces?.[panelId as string]?.stats;
        if (!ui) return false;
        const o = opts as {
          minFrames: number;
          expectState?: string;
          expectErrorCard?: boolean;
          expectCodes?: string[];
          expectClicks?: number;
          expectStates?: Record<string, unknown>;
        };
        if (Number(ui.frames ?? 0) < o.minFrames) return false;
        if (o.expectState !== undefined && ui.state !== o.expectState) return false;
        if (o.expectErrorCard !== undefined && Boolean(ui.errorCard) !== o.expectErrorCard) return false;
        if (o.expectCodes !== undefined && !o.expectCodes.includes(ui.code)) return false;
        if (o.expectClicks !== undefined && Number(ui.stateValues?.boost_clicks) !== o.expectClicks) return false;
        if (o.expectStates !== undefined) {
          for (const [k, v] of Object.entries(o.expectStates)) {
            if (ui.stateValues?.[k] !== v) return false;
          }
        }
        return ui;
      },
      [panelId, { ...opts, expectState }] as const,
      // The next animation frame can already show Held for a new draw.
      { timeout: WAIT_MS, polling: expectState === 'ready' ? 'raf' : 100 },
    );
    try {
      return await match.jsonValue() as UiStats;
    } finally {
      await match.dispose();
    }
  } catch (e) {
    const diag = await page.evaluate(() => (window as any).caliperBlueprint?.debugState?.() ?? null).catch(() => null);
    throw new Error(`${e}; state=${JSON.stringify(diag)?.slice(0, 3000)}; console=${consoleLines.slice(-20).join(' | ')}`);
  }
}

async function pacedClick(
  page: Page,
  panelId: string,
  x: number,
  y: number,
  consoleLines: string[],
  opts?: { shift?: boolean },
): Promise<UiStats> {
  const cur = await waitUiStats(page, panelId, { minFrames: 1, expectErrorCard: false }, consoleLines);
  await page.mouse.move(x, y);
  const hovered = await waitUiStats(page, panelId, { minFrames: cur.frames + 1, expectErrorCard: false }, consoleLines);
  if (opts?.shift) await page.keyboard.down('Shift');
  await page.mouse.down();
  const pressed = await waitUiStats(page, panelId, { minFrames: hovered.frames + 1, expectErrorCard: false }, consoleLines);
  await page.mouse.up();
  const released = await waitUiStats(page, panelId, { minFrames: pressed.frames + 1, expectErrorCard: false }, consoleLines);
  if (opts?.shift) {
    await page.keyboard.up('Shift');
    return waitUiStats(page, panelId, { minFrames: released.frames + 1, expectErrorCard: false }, consoleLines);
  }
  return released;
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
  // The probe panels draw the data their sources already hold. These browser fixtures send no evaluation commands.
  const probePages = (): Json => {
    const tensors: Json = {
      labels: { shape: [512], dtype: 'f32', values: Array.from({ length: 512 }, (_, i) => i % 10), truncated: false },
    };
    for (let p = 0; p < 8; p++) {
      tensors[`images_${p}`] = {
        shape: [64, 784], dtype: 'f32', truncated: false,
        values: Array.from({ length: 64 * 784 }, (_, i) => (i % 28) / 27),
      };
    }
    return tensors;
  };
  const partialReply = (rows: number): Json => ({
    shape: [rows, 12], dtype: 'f32', generation: 1, truncated: false,
    values: Array.from({ length: rows }, () => [1, 99, ...Array(10).fill(Math.log(0.1))]).flat(),
  });
  const probeCases = [
    {
      name: 'digit_occlusion', panel: 'probe_stage', piece: 'mnist_transform_probe/8',
      states: { probe_method: 'occlusion', probe_digit: 511 } as Record<string, unknown>,
      extra: {} as Json,
      expectStates: { probe_count: 512, probe_digit: 511 } as Record<string, unknown>, widget: 'Probe Digit', primitives: true,
    },
    {
      name: 'spatial_robustness', panel: 'landscape', piece: 'spatial_robustness/2',
      states: { probe_digit: 511 } as Record<string, unknown>,
      extra: {
        eval_reply: partialReply(1 + 6 * 13 * 31),
        draws: { shape: [512, 50], dtype: 'f32', values: Array.from({ length: 512 * 50 }, () => 0), truncated: false },
      } as Json,
      expectStates: { probe_digit: 511, sr_land_done: 0 } as Record<string, unknown>, widget: 'Test Digit', primitives: true,
    },
    {
      name: 'spatial_robustness', panel: 'probe_scores', piece: 'mnist_probe_scores/4',
      states: { probe_digit: 511, sr_digit: 511, sr_true: 1, sr_wrong: 0,
        ...Object.fromEntries(Array.from({ length: 10 }, (_, c) => [`sr_score_${c}`, c === 1 ? 0.91 : 0.01])),
      } as Record<string, unknown>,
      extra: {
        eval_reply: partialReply(256 * 9),
      } as Json,
      expectStates: { probe_digit: 511, sr_digit: 511, sr_scan_digits: 0 } as Record<string, unknown>, widget: '', primitives: true,
    },
    {
      name: 'spatial_robustness', panel: 'robustness_chart', piece: 'robustness_chart/1',
      states: { sr_acc_natural: -1, sr_acc_random: -1, sr_acc_worst: -1, sr_acc_grid: -1, sr_acc_step: -1 } as Record<string, unknown>,
      extra: {} as Json,
      // The chart draws a plot of the served series, with the step cursor.
      series: true,
      expectStates: {} as Record<string, unknown>, widget: '', primitives: false,
    },
  ];
  for (const c of probeCases) {
    const name = c.name;
    test(`${name} ${c.panel} displays from its served sources without write commands`, async ({ page }, info) => {
      test.skip(info.project.name === 'canvas2d', 'UI pieces draw with WebGPU');
      test.setTimeout(120_000);
      const source = fs.readFileSync(path.join(REPO, `examples/mnist/pieces/${c.piece}/ui.luau`), 'utf8');
      const fixtureDir = process.env.CALIPER_EXEMPLAR_LIVE_DIR;
      let mock: MockApp;
      if (fixtureDir && name === 'digit_occlusion') {
        mock = JSON.parse(fs.readFileSync(path.join(fixtureDir, `fix-pr9-${name}-web.json`), 'utf8'));
      } else {
        mock = standaloneUiMock(name, c.panel, name, source, c.states, false);
        mock.data[name][c.panel].data.tensors = { ...probePages(), ...c.extra };
        if (name === 'digit_occlusion') {
          mock.data[name][c.panel].data.series = { loss: { x: f64([99]), y: f64([0.12]) } };
        } else if (c.series) {
          const steps = Array.from({ length: 64 }, (_, i) => 2 * (i + 1));
          const line = (level: number) => ({ x: f64(steps), y: f64(steps.map((_, i) => level + 0.001 * i)) });
          mock.data[name][c.panel].data.series = {
            natural: line(0.9), random: line(0.8), worst: line(0.5),
          };
        }
      }
      const errors: string[] = [];
      page.on('pageerror', (e) => errors.push(e.message));
      await mockApp(page, mock, WASM);
      await page.setViewportSize({ width: 1440, height: 900 });
      await openBlueprint(page, name);
      const stats = await waitUiStats(page, c.panel, {
        minFrames: 3, expectState: 'ready', expectErrorCard: false, expectStates: c.expectStates,
      }, errors);
      expect(stats.state).toBe('ready');
      if (c.widget) expect(stats.widgets.some((w) => w.label === c.widget)).toBe(true);
      if (c.primitives) expect(stats.canvasPrimitivesDrawn).toBeGreaterThan(0);
      if (c.series) expect(stats.plotPointsDrawn).toBeGreaterThan(0);
      expect(stats.commandsQueued).toBe(0);
      expect(mock.requests.every((r) => r.name.startsWith('GET ') ||
        ['instrument.list', 'blueprint.get', 'panel.data'].includes(r.name))).toBe(true);
      expect(errors).toEqual([]);
    });
  }

  test('source gate accepts mixed cadences and a cold evaluation binding', async ({ page }, info) => {
    test.skip(info.project.name === 'canvas2d', 'UI pieces draw with WebGPU');
    // The project test policy permits this two-minute hang guard. WAIT_MS is the shared WebGPU startup guard.
    test.setTimeout(120_000);
    const script = `--!strict
return { draw = function(ctx: UiContext): ()
    local evaluation = sources.tensor("probs")
    ui.text(if evaluation then "Evaluated" else "Awaiting evaluation")
    state.set("has_evaluation", evaluation ~= nil)
    state.set("evaluation_value", if evaluation then evaluation.values[1] else -1)
    local left = sources.tensor("left")
    if left then state.set("left_value", left.values[1]) end
    if ui.button("Review step 10") then cursor.set(10) end
    ui.text("Step " .. tostring(ctx.step or 0))
    state.set("drawn_step", ctx.step or 0)
    if ui.button("Resume") then state.set("resume_step", ctx.step or 0) end
end }`;
    const mock = standaloneUiMock('loading_gate', 'pair', 'Source Pair', script, {}, false);
    const panel = mock.data.loading_gate.pair;
    panel.data.tensors = { left: { dtype: 'f32', shape: [1], values: [1] } };
    panel.data.cursor_info = { step: 30, first: 10, latest: 30, live: true, playing: false,
      speed: 10, has_history: true, steps: [10, 30] };
    panel.data.bound_sources = [
      { source: 'left', slot: 'left', state: 'ready', step: 1 },
      { source: 'right', slot: 'right', state: 'pending', step: null },
      { source: 'eval_probs', slot: 'probs', state: 'unavailable', step: null, on_demand: true },
    ];
    await mockApp(page, mock, WASM);
    await openBlueprint(page, 'loading_gate');
    const waitGate = async (state: string, ready: number, shown: number | null, leftValue?: number) => {
      const match = await page.waitForFunction(([state, ready, shown, leftValue]) => {
        const s = (window as any).caliperBlueprint?.debugState()?.uiPieces?.pair?.stats;
        return s?.state === state && s.sourcesReady === ready && s.shownStep === shown &&
          (leftValue === undefined || s.stateValues?.left_value === leftValue) ? s : null;
      }, [state, ready, shown, leftValue], { timeout: WAIT_MS });
      try {
        return await match.jsonValue();
      } finally {
        await match.dispose();
      }
    };
    const loading = await waitGate('loading', 2, null);
    expect(loading.sourcesBound).toBe(3);
    expect(loading.stateValues.drawn_step).toBeUndefined();
    expect(loading.widgetsDrawn).toBe(0);
    expect(loading.partialFrame).toBe(false);
    panel.data.bound_sources[1] = { source: 'right', slot: 'right', state: 'ready', step: 1 };
    panel.version = 'v2';
    const first = await waitGate('ready', 3, 1);
    expect(first.stateValues.drawn_step).toBe(1);
    panel.data.bound_sources[0].step = 2;
    panel.data.bound_sources[1] = { source: 'right', slot: 'right', state: 'pending', step: null };
    panel.version = 'v3';
    const held = await waitGate('loading', 2, 1);
    expect(held.keptLastGoodFrame).toBe(true);
    // A newer live step that is still arriving is the normal flow: its frame carries no held mark.
    expect(held.heldMark).toBe(false);
    expect(held.stateValues.drawn_step).toBe(1);
    expect(held.partialFrame).toBe(false);
    const resume = held.widgets.find((w: any) => w.kind === 'button' && w.label === 'Resume');
    expect(resume).toBeDefined();
    const box = await page.evaluate(() => {
      const canvas = (window as any).caliperBlueprint.uiPieces.canvasOf('pair') as HTMLCanvasElement;
      const r = canvas.getBoundingClientRect();
      return { left: r.left, top: r.top };
    });
    await page.mouse.click(box.left + resume.rect[0] + resume.rect[2] / 2,
      box.top + resume.rect[1] + resume.rect[3] / 2, { delay: 40 });
    await page.waitForFunction(() =>
      (window as any).caliperBlueprint.debugState().uiPieces.pair.stats.stateValues.resume_step === 1);
    panel.data.bound_sources[1] = { source: 'right', slot: 'right', state: 'ready', step: 1 };
    panel.version = 'v4';
    const swapped = await waitGate('ready', 3, 2);
    expect(swapped.stateValues.drawn_step).toBe(2);
    expect(swapped.partialFrame).toBe(false);
    panel.data.bound_sources[1].step = 2;
    panel.version = 'v5';
    const aligned = await waitGate('ready', 3, 2);
    expect(aligned.stateValues.drawn_step).toBe(2);
    panel.data.bound_sources[1].state = 'unavailable';
    panel.version = 'v6';
    const empty = await waitGate('empty', 2, 2);
    expect(empty.keptLastGoodFrame).toBe(false);
    expect(empty.partialFrame).toBe(false);

    // Scrub using the piece while the server still has the latest payload in flight.
    panel.data.bound_sources[0].step = 30;
    panel.data.bound_sources[1] = { source: 'right', slot: 'right', state: 'ready', step: 1 };
    // The server gives an evaluation source without a stated history no step, live or held: the reply
    // has no time axis (its data holds the model step).
    panel.data.bound_sources[2] = { source: 'eval_probs', slot: 'probs', state: 'ready', step: null, on_demand: true };
    panel.data.tensors.left.values = [30];
    panel.data.tensors.probs = { dtype: 'f32', shape: [1], values: [1] };
    panel.version = 'live-30';
    const latest = await waitGate('ready', 3, 30);
    expect(latest.stateValues.left_value).toBe(30);
    const scrub = latest.widgets.find((w: any) => w.label === 'Review step 10');
    await page.mouse.click(box.left + scrub.rect[0] + scrub.rect[2] / 2,
      box.top + scrub.rect[1] + scrub.rect[3] / 2, { delay: 40 });
    const scrubbed = await waitGate('loading', 2, 30);
    expect(scrubbed.keptLastGoodFrame).toBe(true);
    // While the scrub is in flight, the kept frame still holds the reply.
    expect(scrubbed.stateValues.evaluation_value).toBe(1);
    // The kept step 30 frame is marked from the first held frame because the cursor asks for step 10.
    expect(scrubbed.heldMark).toBe(true);
    await expect.poll(() => mock.requests.some((r) => r.name === 'panel.data' && r.args.cursor_step === 10)).toBe(true);

    // An evaluation answers the present model, so at the held cursor of step 10 the piece still reads
    // the newest reply, 1, as in the app. The server sends that reply with no step, so this case is a
    // guard: the controller's exemption for on-demand sources matters for a source with a stated
    // history, which the next test checks.
    const evaluationAtHeldCursor = 1;
    panel.data.bound_sources[0].step = 10;
    panel.data.tensors.left.values = [10];
    panel.version = 'held-10';
    const retained = await waitGate('ready', 3, 10);
    expect(retained.stateValues.left_value).toBe(10);
    expect(retained.stateValues.evaluation_value).toBe(evaluationAtHeldCursor);
    expect(retained.stateValues.has_evaluation).toBe(true);
    expect(retained.heldMark).toBe(false);

    panel.data.bound_sources[0] = { source: 'left', slot: 'left', state: 'ready', step: 30, no_history: true };
    panel.data.bound_sources[1].step = 10;
    panel.data.bound_sources[2].no_history = true;
    panel.data.tensors.left.values = [30];
    panel.version = 'newest-only-at-held-10';
    await page.evaluate(() => (window as any).caliperBlueprint.refresh());
    const newestOnly = await waitGate('ready', 3, 10, 30);
    expect(newestOnly.stateValues.left_value).toBe(30);
    expect(newestOnly.stateValues.evaluation_value).toBe(evaluationAtHeldCursor);
    expect(newestOnly.heldMark).toBe(false);

    panel.data.programs = [{ run_attached: true }];
    await page.evaluate(() => { (window as any).caliperBlueprint.runProgress = { state: 'running' }; });
    panel.version = 'run-can-evaluate';
    await page.evaluate(() => (window as any).caliperBlueprint.refresh());
    await expect.poll(() => page.evaluate(() =>
      (window as any).caliperBlueprint.debugState().uiPieces.pair.stats.canEvaluate)).toBe(true);
    await page.evaluate(() => { (window as any).caliperBlueprint.runProgress = { state: 'disconnected' }; });
    await page.evaluate(() => (window as any).caliperBlueprint.refresh());
    await expect.poll(() => page.evaluate(() =>
      (window as any).caliperBlueprint.debugState().uiPieces.pair.stats.canEvaluate)).toBe(false);

    // The run state reaches the piece as ctx.run_state: each word, then nil when no script is attached.
    for (const word of ['none', 'running', 'pausing', 'paused', 'stepping', 'finished']) {
      panel.data.run_state = word;
      panel.version = `run-state-${word}`;
      await page.evaluate(() => (window as any).caliperBlueprint.refresh());
      await expect.poll(() => page.evaluate(() =>
        (window as any).caliperBlueprint.debugState().uiPieces.pair.stats.runState)).toBe(word);
    }
    delete panel.data.run_state;
    panel.version = 'run-state-none';
    await page.evaluate(() => (window as any).caliperBlueprint.refresh());
    await expect.poll(() => page.evaluate(() =>
      (window as any).caliperBlueprint.debugState().uiPieces.pair.stats.runState)).toBe(null);
  });

  test('a recorded evaluation keeps its reply while a scrub is in flight', async ({ page }, info) => {
    test.skip(info.project.name === 'canvas2d', 'UI pieces draw with WebGPU');
    // The project test policy permits this two-minute hang guard. WAIT_MS is the shared WebGPU startup guard.
    test.setTimeout(120_000);
    const script = `--!strict
return { draw = function(ctx: UiContext): ()
    local recorded = sources.tensor("recorded")
    local newest = sources.tensor("newest")
    state.set("recorded_value", if recorded then recorded.values[1] else -1)
    state.set("newest_value", if newest then newest.values[1] else -1)
    state.set("drawn_step", ctx.step or 0)
    if ui.button("Review step 10") then cursor.set(10) end
end }`;
    const mock = standaloneUiMock('recorded_eval', 'pair', 'Recorded Evaluation', script, {}, false);
    const panel = mock.data.recorded_eval.pair;
    panel.data.cursor_info = { step: 30, first: 10, latest: 30, live: true, playing: false,
      speed: 10, has_history: true, steps: [10, 30] };
    // As the server sends them at a live cursor: the evaluation source with a stated history carries the
    // step of its reply, and the one without a stated history carries no step.
    panel.data.bound_sources = [
      { source: 'eval_recorded', slot: 'recorded', state: 'ready', step: 30, on_demand: true },
      { source: 'eval_reply', slot: 'newest', state: 'ready', step: null, on_demand: true },
    ];
    panel.data.tensors = {
      recorded: { dtype: 'f32', shape: [1], values: [30] },
      newest: { dtype: 'f32', shape: [1], values: [1] },
    };
    await mockApp(page, mock, WASM);
    await openBlueprint(page, 'recorded_eval');
    const live = await waitUiStats(page, 'pair', {
      minFrames: 1, expectState: 'ready', expectStates: { recorded_value: 30 },
    }, []);
    expect(live.stateValues.newest_value).toBe(1);
    const box = await page.evaluate(() => {
      const canvas = (window as any).caliperBlueprint.uiPieces.canvasOf('pair') as HTMLCanvasElement;
      const r = canvas.getBoundingClientRect();
      return { left: r.left, top: r.top };
    });
    const review = live.widgets.find((w) => w.label === 'Review step 10');
    expect(review).toBeDefined();
    const [x, y, width, height] = review!.rect;
    await page.mouse.click(box.left + x + width / 2, box.top + y + height / 2, { delay: 40 });
    // The scrub is in flight: the piece draws at step 10 before the held payload comes. It keeps the
    // recorded reply of step 30 and the newest reply, and it never reads nil, which would make it ask
    // again. The held payload then brings the recorded reply of step 10.
    const inFlight = await waitUiStats(page, 'pair', {
      minFrames: 1, expectStates: { drawn_step: 10 },
    }, []);
    expect(inFlight.stateValues.recorded_value).toBe(30);
    expect(inFlight.stateValues.newest_value).toBe(1);
    panel.data.bound_sources[0].step = 10;
    panel.data.tensors.recorded.values = [10];
    panel.version = 'held-10';
    const retained = await waitUiStats(page, 'pair', {
      minFrames: 1, expectStates: { recorded_value: 10 },
    }, []);
    expect(retained.stateValues.newest_value).toBe(1);
  });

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

  test.describe('piece text input on a scaled canvas', () => {
    test.use({ deviceScaleFactor: 2 });

    test('focus and local clipboard survive a canvas resize', async ({ page }, info) => {
      test.skip(info.project.name === 'canvas2d', 'UI pieces draw with WebGPU');
      if (!VIEWS_FILES.every((f) => fs.existsSync(path.join(WASM, f)))) {
        appSideMissing(info, `needs the WebAssembly views in ${WASM}`);
      }

      const script = `
return { draw = function(_ctx: UiContext)
    local saved = state.get("filter")
    local filter = if type(saved) == "string" then saved else ""
    local edited, changed = ui.input_text("Filter", filter)
    if changed then state.set("filter", edited) end
end }
`;
      const consoleLines: string[] = [];
      const pageErrors: string[] = [];
      page.on('console', (message) => consoleLines.push(message.text()));
      page.on('pageerror', (error) => pageErrors.push(error.message));

      const panel = 'editor';
      const mock = standaloneUiMock('ui_text_resize', panel, 'Text Editor', script);
      await mockApp(page, mock, WASM);
      await page.setViewportSize({ width: 800, height: 600 });
      await openBlueprint(page, 'ui_text_resize');
      const before = await waitUiStats(page, panel, { minFrames: 3, expectErrorCard: false }, consoleLines);
      const input = before.widgets.find((widget) => widget.kind === 'input_text' && widget.label === 'Filter');
      expect(input).toBeDefined();

      const canvasSize = () => page.evaluate((id) => {
        const canvas = (window as any).caliperBlueprint.uiPieces.canvasOf(id) as HTMLCanvasElement;
        const rect = canvas.getBoundingClientRect();
        return { left: rect.left, top: rect.top, width: rect.width, pixels: canvas.width };
      }, panel);
      const size = await canvasSize();
      expect(size.pixels).toBeGreaterThan(size.width);
      await page.mouse.click(size.left + input!.rect[0] + input!.rect[2] / 4,
        size.top + input!.rect[1] + input!.rect[3] / 2);
      await page.keyboard.type('ab');
      const typed = await waitUiStats(page, panel, {
        minFrames: before.frames + 1,
        expectErrorCard: false,
        expectStates: { filter: 'ab' },
      }, consoleLines);

      await page.keyboard.press('Control+A');
      await page.keyboard.press('Control+C');
      await page.keyboard.press('End');
      await page.keyboard.press('Control+V');
      const beforeResize = await waitUiStats(page, panel, {
        minFrames: typed.frames + 1,
        expectErrorCard: false,
        expectStates: { filter: 'abab' },
      }, consoleLines);
      await page.keyboard.press('Control+Z');
      const restored = await waitUiStats(page, panel, {
        minFrames: beforeResize.frames + 1,
        expectErrorCard: false,
        expectStates: { filter: 'ab' },
      }, consoleLines);

      await page.setViewportSize({ width: 1024, height: 720 });
      await expect.poll(async () => (await canvasSize()).width).toBeGreaterThan(size.width);
      await page.keyboard.press('End');
      await page.keyboard.press('Control+V');
      const pasted = await waitUiStats(page, panel, {
        minFrames: restored.frames + 1,
        expectErrorCard: false,
        expectStates: { filter: 'abab' },
      }, consoleLines);
      expect(pasted.stateValues.filter).toBe('abab');
      expect(pageErrors).toEqual([]);
    });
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

    const cases: { id: string; codes: string[]; source: string; message?: string }[] = [
      {
        id: 'err_type',
        codes: [PIECE_UI_TYPE_ERROR],
        source: '--!strict\nlocal function draw(_ctx: UiContext): ()\n    local bad: number = "oops"\n    ui.text(tostring(bad))\nend\nreturn { draw = draw }\n',
      },
      {
        id: 'err_image_size',
        // 32,768 x 32,768 pixels reserve 4 GiB of texture before they allocate, which also wraps the 32-bit
        // size_t of wasm32; the reservation refuses the call before any allocation.
        codes: [PROGRAM_UI_OVER_MEMORY],
        message: 'native memory limit',
        source: '--!strict\nlocal function draw(_ctx: UiContext): ()\n    local _i = ui.image("huge", { shape = { 32768, 32768, 4 }, dtype = "f32", values = { 0.5 } })\nend\nreturn { draw = draw }\n',
      },
      {
        id: 'err_draw_memory',
        // Up to 1,500,000 rectangles grow the draw list past the 128 MiB frame host budget, which stops the
        // frame long before the wasm32 heap could see an unchecked allocation failure.
        codes: [PROGRAM_UI_OVER_MEMORY],
        source: '--!strict\nlocal function draw(_ctx: UiContext): ()\n    canvas.begin("flood", 400, 300)\n    for i = 1, 1500000 do\n        canvas.rect_filled(i % 380, (i // 380) % 280, 6, 6, theme.accent)\n    end\n    canvas.finish()\nend\nreturn { draw = draw }\n',
      },
      {
        id: 'err_memory',
        codes: [PROGRAM_UI_OVER_MEMORY],
        source: '--!strict\nlocal function draw(_ctx: UiContext): ()\n    local _big = buffer.create(65 * 1024 * 1024)\nend\nreturn { draw = draw }\n',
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
      if (c.message) expect(stats.message, `${c.id}: error message`).toContain(c.message);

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

  test.describe('Sliced Browser UI Pieces', () => {
    const panel = 'slice';
    const instrument = 'sliced_luau';
    // Cross the synchronous VM's 16 million step limit even with one interrupt per iteration.
    const finiteTotal = 16_000_001;
    const finiteAccumulator = `local total = 0
for _i = 1, ${finiteTotal} do
    total += 1
end`;

    test.beforeEach(async ({ page }, info) => {
      test.skip(info.project.name === 'canvas2d', 'UI pieces draw with WebGPU');
      if (!VIEWS_FILES.every((f) => fs.existsSync(path.join(WASM, f)))) {
        appSideMissing(info, `needs the WebAssembly views in ${WASM}`);
      }
      // The Playwright runner enforces this hang guard outside the page.
      test.setTimeout(120_000);
      await page.setViewportSize({ width: 800, height: 600 });
    });

    async function openPiece(page: Page, source: string, configureData?: (data: Json) => void) {
      const pageErrors: string[] = [];
      const consoleLines: string[] = [];
      page.on('pageerror', (e) => pageErrors.push(e.message));
      page.on('console', (m) => consoleLines.push(`[${m.type()}] ${m.text()}`));
      const mock = standaloneUiMock(instrument, panel, 'Sliced Luau', source, {}, false);
      configureData?.(mock.data[instrument][panel].data);
      await mockApp(page, mock, WASM);
      await openBlueprint(page, instrument);
      return { mock, consoleLines, pageErrors };
    }

    async function widgetCenter(page: Page, stats: UiStats, kind: string, label: string) {
      const widget = stats.widgets.find((w) => w.kind === kind && w.label === label);
      expect(widget, `${label} widget reported`).toBeDefined();
      const box = await page.locator(`[data-panel="${panel}"] canvas`).boundingBox();
      expect(box, 'UI piece canvas is visible').not.toBeNull();
      const [x, y, w, h] = widget!.rect;
      return { x: box!.x + x + w / 2, y: box!.y + y + h / 2 };
    }

    async function clickControl(page: Page, stats: UiStats, label: string) {
      const { x, y } = await widgetCenter(page, stats, 'button', label);
      const nextFrame = () => page.evaluate(() => new Promise<void>((resolve) => {
        requestAnimationFrame(() => requestAnimationFrame(() => resolve()));
      }));
      // Pace input with browser frames. Held and Stopped do not advance the piece frame count.
      await page.mouse.move(x, y);
      await nextFrame();
      await page.mouse.down();
      await nextFrame();
      await page.mouse.up();
    }

    test('Finite Module Completion Across Browser Frames', async ({ page }) => {
      const source = `--!strict
${finiteAccumulator}
return { draw = function(_ctx: UiContext): ()
    ui.button(string.format("Result %d", total))
    state.set("slice_total", total)
end }
`;
      // Observe from page load because the module can finish before a runner-side poll.
      await page.addInitScript((id) => {
        const w = window as any;
        const observe = () => {
          const stats: UiStats | undefined = w.caliperBlueprint?.debugState().uiPieces?.[id]?.stats;
          if (stats?.state === 'held' && stats.heldMark && stats.frames === 0) {
            w.__heldBeforeFirstDraw = true;
          } else if (!stats?.frames) {
            requestAnimationFrame(observe);
          }
        };
        requestAnimationFrame(observe);
      }, panel);

      const { consoleLines, pageErrors } = await openPiece(page, source);
      const complete = await waitUiStats(page, panel, {
        minFrames: 1, expectState: 'ready', expectErrorCard: false, expectStates: { slice_total: finiteTotal },
      }, consoleLines);
      expect(await page.evaluate(() => (window as any).__heldBeforeFirstDraw), 'Held before the first result').toBe(true);
      expect(complete.widgets.some((w) => w.label === `Result ${finiteTotal}`)).toBe(true);
      expect(pageErrors).toEqual([]);
    });

    test('Finite Bound-Source Draw Across Browser Frames', async ({ page }) => {
      const step = 12;
      const value = 42;
      const initialProbeX = 9;
      const editedProbeX = 10;
      const label = `Bound input ${value}`;
      const source = `--!strict
return { draw = function(_ctx: UiContext): ()
    local probe_x = state.get("probe_x")
    local input = sources.tensor("input")
    if not input then error("expected bound input") end
    local value = input.values[1]
    -- The plain child contributes only the button's geometry.
    ui.area("body", 0.1, 0.1, 0.5, 0.5, function(): ()
        ui.button("Bound input " .. tostring(value))
    end)
    -- The accumulator runs at the top level of draw after the child callback returns.
    if state.get("bound_draw_total") == nil then
        if type(probe_x) ~= "number" then error("expected numeric probe_x") end
        state.set("probe_x", probe_x)
        state.set("bound_draw_probe_x", probe_x)
        state.set("bound_draw_value", value)
        ${finiteAccumulator.replaceAll('\n', '\n        ')}
        state.set("bound_draw_total", total)
    end
end }
`;

      type DrawObservation = {
        held: boolean;
        premature: UiStats | null;
        edit: { previous: unknown; shared: unknown; accepted: boolean } | null;
        first: UiStats | null;
        shared: Record<string, unknown> | null;
      };
      await page.addInitScript(({ id, label, editedProbeX }) => {
        const w = window as any;
        const observed: DrawObservation = { held: false, premature: null, edit: null, first: null, shared: null };
        w.__boundDrawObservation = observed;
        const observe = () => {
          const blueprint = w.caliperBlueprint;
          const pageState = blueprint?.debugState();
          const stats: (UiStats & { shownStep: number | null }) | undefined = pageState?.uiPieces?.[id]?.stats;
          if (stats?.partialFrame) observed.premature = stats;
          if (stats?.state === 'held' && stats.heldMark) {
            observed.held = true;
            if (stats.frames !== 0 || stats.shownStep !== null ||
                stats.stateValues.bound_draw_probe_x !== undefined ||
                stats.stateValues.bound_draw_value !== undefined || stats.stateValues.bound_draw_total !== undefined ||
                stats.widgets.some((widget) => widget.label === label)) {
              observed.premature = stats;
            }
            if (stats.frames === 0 && !observed.edit) {
              const views = blueprint.uiPieces;
              const handle = views.mounts.get(id).handle;
              const feed = handle.feedUiState;
              let accepted = false;
              // The feed accepts state now. The next browser frame publishes statistics.
              handle.feedUiState = (states: Record<string, unknown>) => {
                const ok: boolean = feed.call(handle, states);
                accepted = ok && states.probe_x === editedProbeX;
                return ok;
              };
              try {
                views.localState.probe_x = editedProbeX;
                views.syncStates();
              } finally {
                handle.feedUiState = feed;
              }
              observed.edit = {
                previous: stats.stateValues.probe_x,
                shared: blueprint.debugState().localState.probe_x,
                accepted,
              };
            }
          }
          if (stats?.frames) {
            observed.first = stats;
            observed.shared = pageState.localState;
          } else {
            requestAnimationFrame(observe);
          }
        };
        requestAnimationFrame(observe);
      }, { id: panel, label, editedProbeX });

      const { pageErrors } = await openPiece(page, source, (data) => {
        data.states = { probe_x: initialProbeX };
        data.tensors = { input: { dtype: 'f32', shape: [1], values: [value] } };
        data.bound_sources = [{ source: 'input', slot: 'input', state: 'ready', step }];
      });
      const match = await page.waitForFunction(() => {
        const observed = (window as any).__boundDrawObservation;
        return observed?.first ? observed : false;
      }, undefined, { timeout: WAIT_MS });
      const { held, premature, edit, first, shared } = await match.jsonValue() as DrawObservation;
      await match.dispose();
      expect(held, 'Held before the first bound frame').toBe(true);
      expect(premature).toBeNull();
      expect(edit, 'The page edit reached the state feed during Held').toEqual({
        previous: initialProbeX, shared: editedProbeX, accepted: true,
      });
      expect(first).toMatchObject({
        state: 'ready', sourcesBound: 1, sourcesReady: 1, shownStep: step, partialFrame: false, errorCard: false,
        stateValues: { bound_draw_value: value, bound_draw_total: finiteTotal, bound_draw_probe_x: initialProbeX },
      });
      expect(first?.widgets.some((widget) => widget.kind === 'button' && widget.label === label)).toBe(true);
      expect(pageErrors).toEqual([]);
      expect(shared, 'The draw still publishes unrelated writes to the page').toMatchObject({
        bound_draw_probe_x: initialProbeX, bound_draw_value: value, bound_draw_total: finiteTotal,
      });
      expect({ panel: first?.stateValues.probe_x, page: shared?.probe_x }, 'The first publication preserves the page edit')
        .toEqual({ panel: editedProbeX, page: editedProbeX });
    });

    test('Held Draw Output, Stop, and Fresh Restart', async ({ page }) => {
      const source = `--!strict
local marker = 0
local loop = false
return { draw = function(_ctx: UiContext): ()
    if ui.button("Set Marker") then
        marker += 1
    end
    local start = ui.button("Start Loop")
    local swatch = canvas.reserve("Result", 32, 32)
    local color = if loop then theme.rule elseif marker == 0 then theme.accent else theme.warning
    canvas.rect_filled(swatch.x, swatch.y, swatch.w, swatch.h, color)
    if loop then
        state.set("unfinished_write", true)
        while true do end
    end
    state.set("slice_marker", marker)
    -- Publish the click in this draw. The next draw runs the loop.
    loop = start
    state.set("loop_armed", loop)
end }
`;
      const { consoleLines, pageErrors } = await openPiece(page, source);
      const waitState = (state: string, expectStates?: Record<string, unknown>) =>
        waitUiStats(page, panel, { minFrames: 1, expectState: state, expectErrorCard: false, expectStates }, consoleLines);
      const initial = await waitState('ready', { slice_marker: 0 });
      const center = await widgetCenter(page, initial, 'canvas', 'Result');
      const clip = { x: Math.floor(center.x), y: Math.floor(center.y), width: 1, height: 1 };
      const swatch = async () => decodePng(await page.screenshot({ clip })).at(0, 0);
      const initialColor = await swatch();

      await clickControl(page, initial, 'Set Marker');
      const complete = await waitState('ready', { slice_marker: 1 });
      const completeColor = await swatch();
      expect(completeColor).not.toEqual(initialColor);

      await clickControl(page, complete, 'Start Loop');
      // A draw that began before mouse release can also be held.
      const held = await waitState('held', { loop_armed: true });
      expect(held.heldMark).toBe(true);
      expect(held.stateValues.slice_marker).toBe(1);
      expect(held.stateValues.unfinished_write).toBeUndefined();
      expect(await swatch()).toEqual(completeColor);

      const lock = page.getByRole('button', { name: 'Lock Layout' });
      await expect(lock).toHaveAttribute('aria-pressed', 'false');
      await lock.click();
      await expect(lock).toHaveAttribute('aria-pressed', 'true');
      const stillHeld = await waitState('held');
      expect(stillHeld.frames).toBe(held.frames);

      await clickControl(page, stillHeld, 'Stop');
      const stopped = await waitState('stopped');
      expect(stopped.frames).toBe(held.frames);
      expect(stopped.stateValues.slice_marker).toBe(1);
      expect(stopped.stateValues.unfinished_write).toBeUndefined();
      expect(await swatch()).toEqual(completeColor);

      await clickControl(page, stopped, 'Restart');
      const restarted = await waitState('ready', { slice_marker: 0, loop_armed: false });
      expect(restarted.stateValues.unfinished_write).toBeUndefined();
      expect(await swatch()).toEqual(initialColor);
      const localState = await page.evaluate(() => (window as any).caliperBlueprint.debugState().localState);
      expect(localState.unfinished_write).toBeUndefined();
      expect(pageErrors).toEqual([]);
    });

    test('Pre-Draw Module Loop and Source Replacement', async ({ page }) => {
      const source = `--!strict
local function initialize(): ()
    while true do end
end
initialize()
return { draw = function(_ctx: UiContext): ()
    state.set("first_output", "old module")
end }
`;
      const { mock, consoleLines, pageErrors } = await openPiece(page, source);
      const waitState = (state: string) =>
        waitUiStats(page, panel, { minFrames: 0, expectState: state, expectErrorCard: false }, consoleLines);
      const held = await waitState('held');
      expect(held.heldMark).toBe(true);
      expect(held.frames).toBe(0);
      expect(held.stateValues.first_output).toBeUndefined();

      await clickControl(page, held, 'Stop');
      const stopped = await waitState('stopped');
      expect(stopped.frames).toBe(0);
      expect(stopped.stateValues.first_output).toBeUndefined();

      await clickControl(page, stopped, 'Restart');
      const heldAgain = await waitState('held');
      expect(heldAgain.frames).toBe(0);

      // The page's normal panel.data refresh supplies a different piece to the same mount.
      const replacement = mock.data[instrument][panel];
      replacement.version = 'v2';
      replacement.data.ui_piece.piece.hash = 'sha256:' + '1'.repeat(64);
      replacement.data.ui_piece.source = `--!strict
return { draw = function(_ctx: UiContext): ()
    ui.button("Replacement")
    state.set("first_output", "replacement")
end }
`;
      const complete = await waitUiStats(page, panel, {
        minFrames: 1, expectState: 'ready', expectErrorCard: false, expectStates: { first_output: 'replacement' },
      }, consoleLines);
      expect(complete.widgets.some((w) => w.label === 'Replacement')).toBe(true);
      expect(pageErrors).toEqual([]);
    });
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
    local steps = w.steps
    if steps == nil or #steps ~= 2 or steps[1] ~= 0 or steps[2] ~= 12 then
        error("unexpected tensor row steps")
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
        weights: { shape: [2, 2], dtype: 'f32', values: f64([1.0, 2.0, 3.0, 4.0]),
          steps: f64([0, 12]), truncated: false },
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

    const traceRows = 8_192;
    const traceClasses = 10;
    const traceWireLimit = 65_536;
    const traceShape = [traceRows, traceClasses];
    const traceValues = Float32Array.from({ length: traceRows * traceClasses }, (_, i) => i / 8 - 32);
    const traceSteps = Array.from({ length: traceRows }, (_, i) => 23 + 3 * i + Math.floor(i / 2));
    const traceScript = `--!strict
local checked = false
local function draw(_ctx: UiContext): ()
    ui.text("Retained Digit Trace")
    if checked then
        state.set("trace_checked", true)
        return
    end
    if sources.tensor_step("trajectory") ~= ${traceSteps[traceRows - 1]} or
       sources.tensor_generation == nil or sources.tensor_generation("trajectory") ~= 7 then
        error("unexpected retained trace binding")
    end
    local trace = sources.tensor("trajectory")
    if trace == nil or trace.dtype ~= "f32" or trace.truncated ~= false or trace.generation ~= 7 or
       #trace.shape ~= 2 or trace.shape[1] ~= ${traceRows} or trace.shape[2] ~= ${traceClasses} or
       #trace.values ~= ${traceValues.length} then
        error("unexpected retained trace tensor")
    end
    for i, value in ipairs(trace.values) do
        if value ~= (i - 1) / 8 - 32 then error("unexpected trace value at " .. tostring(i)) end
    end
    local steps = trace.steps
    if steps == nil or #steps ~= ${traceRows} then error("missing retained trace steps") end
    for i, step in ipairs(steps) do
        local row = i - 1
        if step ~= 23 + 3 * row + math.floor(row / 2) then
            error("unexpected trace step at " .. tostring(i))
        end
    end
    checked = true
    state.set("trace_checked", true)
end
return { draw = draw }
`;
    const traceMock = standaloneUiMock('ui_full_trace', 'trace', 'Retained Digit Trace', traceScript, {}, false);
    const tracePanel = traceMock.data.ui_full_trace.trace;
    tracePanel.data.step = traceSteps[traceRows - 1];
    tracePanel.data.bound_sources = [
      { source: 'digit_trajectory', slot: 'trajectory', state: 'ready', step: tracePanel.data.step },
    ];
    tracePanel.data.tensors = {
      trajectory: { shape: traceShape, dtype: 'f32', generation: 7,
        values: f64(traceValues.subarray(0, traceWireLimit)), steps: f64(traceSteps), truncated: true },
    };
    tracePanel.data.raw_sources = {
      trajectory: { source: 'digit_trajectory', shape: traceShape, dtype: 'f32',
        base64: Buffer.from(traceValues.buffer).toString('base64') },
    };
    mock.blueprints.ui_full_trace = traceMock.blueprints.ui_full_trace;
    mock.data.ui_full_trace = traceMock.data.ui_full_trace;
    await openBlueprint(page, 'ui_full_trace');
    const traceStats = await waitUiStats(page, 'trace', {
      minFrames: 1, expectErrorCard: false, expectStates: { trace_checked: true },
    }, consoleLines);
    expect(traceStats.state).toBe('ready');
    expect(traceStats.sourcesBound).toBe(1);
    expect(traceStats.sourcesReady).toBe(1);
    expect(traceStats.widgetsDrawn).toBeGreaterThan(0);

    const allowed = mock.requests.every((r) =>
      r.name === 'blueprint.get' || r.name === 'panel.data' || r.name.startsWith('GET caliper-views'),
    );
    expect(allowed, `unexpected write commands: ${JSON.stringify(mock.requests.map((r) => r.name))}`).toBe(true);
    expect(pageErrors).toEqual([]);
  });

  test('interactive canvas pointer capture, wheel ownership, image, plot controls, and canvas-in-plot refusal', async ({ page }, info) => {
    test.skip(info.project.name === 'canvas2d', 'UI pieces draw with WebGPU');
    if (!VIEWS_FILES.every((f) => fs.existsSync(path.join(WASM, f)))) {
      appSideMissing(info, `needs the WebAssembly views in ${WASM}`);
    }
    test.setTimeout(180_000);

    const pageErrors: string[] = [];
    const consoleLines: string[] = [];
    page.on('pageerror', (e) => pageErrors.push(e.message));
    page.on('console', (m) => consoleLines.push(`[${m.type()}] ${m.text()}`));

    const interactScript = `--!strict

local prev_active: boolean = false
local recorded_plot_coords: boolean = false

local function draw(ctx: UiContext): ()
    local raw_pad_x: any = state.get("pad_x")
    local pad_x: number = if type(raw_pad_x) == "number" then raw_pad_x else 60
    local raw_pad_y: any = state.get("pad_y")
    local pad_y: number = if type(raw_pad_y) == "number" then raw_pad_y else 48
    local raw_pad_clicks: any = state.get("pad_clicks")
    local pad_clicks: number = if type(raw_pad_clicks) == "number" then raw_pad_clicks else 0
    local raw_pad_wheel: any = state.get("pad_wheel")
    local pad_wheel: number = if type(raw_pad_wheel) == "number" then raw_pad_wheel else 0
    local raw_pad_shift: any = state.get("pad_shift")
    local pad_shift: boolean = if type(raw_pad_shift) == "boolean" then raw_pad_shift else false
    local raw_release_count: any = state.get("release_count")
    local release_count: number = if type(raw_release_count) == "number" then raw_release_count else 0
    local raw_outside_seen: any = state.get("outside_seen")
    local outside_seen: boolean = if type(raw_outside_seen) == "boolean" then raw_outside_seen else false
    local raw_sel_tex: any = state.get("selected_tex")
    local selected_tex: number = if type(raw_sel_tex) == "number" then raw_sel_tex else -1
    local raw_picked_cell: any = state.get("picked_cell")
    local picked_cell: number = if type(raw_picked_cell) == "number" then raw_picked_cell else 0
    local raw_thresh: any = state.get("thresh")
    local cur_thresh: number = if type(raw_thresh) == "number" then raw_thresh else 1.5

    ui.text("Standalone Interaction")

    ui.row(function(): ()
        ui.scroll("outer_scroll", 270, 124, function(): ()
            local box, inp = canvas.reserve("pad", 220, 96)
            if inp.active ~= prev_active then
                prev_active = inp.active
                state.set("drag_active", inp.active)
            end
            if inp.active and (inp.x < 0 or inp.y < 0 or inp.x > box.w or inp.y > box.h) then
                if not outside_seen then
                    outside_seen = true
                    state.set("outside_seen", true)
                end
            end
            if not table.isfrozen(inp.buttons_clicked) or not table.isfrozen(inp.buttons_released) or
               not table.isfrozen(inp.buttons_down) or not table.isfrozen(inp.buttons_double_clicked) then
                error("CanvasInput buttons_* tables must be readonly")
            end
            if inp.buttons_released.left ~= inp.released or inp.buttons_clicked.left ~= inp.clicked or
               inp.buttons_down.left ~= inp.down or inp.buttons_double_clicked.left ~= inp.double_clicked then
                error("CanvasInput primary booleans diverged from buttons_*.left")
            end
            if inp.released then
                release_count = release_count + 1
                state.set("release_count", release_count)
            end
            if inp.clicked then
                pad_clicks = pad_clicks + 1
                pad_shift = inp.mods.shift
                pad_x = math.clamp(math.floor(inp.x + 0.5), 0, 220)
                pad_y = math.clamp(math.floor(inp.y + 0.5), 0, 96)
                state.set("pad_clicks", pad_clicks)
                state.set("pad_shift", pad_shift)
                state.set("pad_x", pad_x)
                state.set("pad_y", pad_y)
            end
            if inp.wheel ~= 0 then
                pad_wheel = math.floor((pad_wheel + inp.wheel) * 100.0 + 0.5) / 100.0
                state.set("pad_wheel", pad_wheel)
            end

            local bx = math.floor(box.x)
            local by = math.floor(box.y)
            local bw = math.floor(box.w)
            local bh = math.floor(box.h)
            canvas.rect_filled(bx, by, bw, bh, theme.deep)
            canvas.line(bx, by + pad_y, bx + bw, by + pad_y, theme.rule, 1.0)
            canvas.line(bx + pad_x, by, bx + pad_x, by + bh, theme.rule, 1.0)
            local marker_col = if pad_shift then theme.warning else theme.accent
            canvas.circle_filled(bx + pad_x, by + pad_y, 6.0, marker_col)
            canvas.rect(bx, by, bw, bh, theme.rule, 1.0)

            ui.dummy(10, 240)
        end)

        local digit_tensor = sources.tensor("digit")
        if digit_tensor ~= nil then
            local img_inp = ui.image("digit_img", digit_tensor, {
                width = 84,
                height = 84,
                colormap = "viridis",
                min = 0.0,
                max = 1.0,
                border = true,
            })
            local tx = img_inp.tex_x
            local ty = img_inp.tex_y
            if not table.isfrozen(img_inp.buttons_clicked) or not table.isfrozen(img_inp.buttons_down) or
               not table.isfrozen(img_inp.buttons_double_clicked) or not table.isfrozen(img_inp.buttons_released) then
                error("ImageInput buttons_* tables must be readonly")
            end
            if img_inp.buttons_clicked.left ~= img_inp.clicked or img_inp.buttons_down.left ~= img_inp.down or
               img_inp.buttons_double_clicked.left ~= img_inp.double_clicked or img_inp.buttons_released.left ~= img_inp.released then
                error("ImageInput primary booleans diverged from buttons_*.left")
            end
            if img_inp.clicked and tx ~= nil and ty ~= nil then
                selected_tex = ty * 28 + tx
                state.set("selected_tex", selected_tex)
            end
        end
    end)

    ui.text_mono(string.format(
        "pad=(%.0f,%.0f) clicks=%d rel=%d wheel=%.1f tex=%d cell=%d thresh=%.2f",
        pad_x, pad_y, pad_clicks, release_count, pad_wheel, selected_tex, picked_cell, cur_thresh
    ))

    if plot.begin("Confusion", { height = 240, x_min = 0, x_max = 4, y_min = 0, y_max = 4, legend = false }) then
        local mat = sources.tensor("matrix")
        if mat ~= nil then
            plot.heatmap("hm", mat, {
                colormap = "plasma",
                scale_min = 0,
                scale_max = 16,
                x_min = 0,
                x_max = 4,
                y_min = 0,
                y_max = 4,
            })
        end

        local next_thresh, drag_changed = plot.drag_line_x("thresh", cur_thresh, {
            color = theme.accent,
            thickness = 2.0,
        })
        if drag_changed then
            cur_thresh = next_thresh
            state.set("thresh", cur_thresh)
        end

        local p_clicked, px, py = plot.clicked("left")
        if p_clicked then
            local col = math.clamp(math.floor(px), 0, 3)
            local row = math.clamp(3 - math.floor(py), 0, 3)
            picked_cell = row * 4 + col
            state.set("picked_cell", picked_cell)
        end

        local sel_row = math.floor(picked_cell / 4)
        local sel_col = picked_cell % 4
        local cx0, cy0 = plot.plot_to_pixels(sel_col, 4 - sel_row)
        local cx1, cy1 = plot.plot_to_pixels(sel_col + 1, 3 - sel_row)
        plot.draw_rect(cx0, cy0, cx1 - cx0, cy1 - cy0, theme.line, 2.0)

        if not recorded_plot_coords and ctx.frame >= 2 then
            recorded_plot_coords = true
            local cpx, cpy = plot.plot_to_pixels(2.5, 2.5)
            local tpx, tpy = plot.plot_to_pixels(1.5, 1.5)
            local t2x, _ = plot.plot_to_pixels(2.8, 1.5)
            state.set("cell_px", math.floor(cpx + 0.5))
            state.set("cell_py", math.floor(cpy + 0.5))
            state.set("thresh_px", math.floor(tpx + 0.5))
            state.set("thresh_py", math.floor(tpy + 0.5))
            state.set("thresh_target_px", math.floor(t2x + 0.5))
        end

        plot.finish()
    end
end

return {
    draw = draw,
}
`;

    const canvasInPlotScript = `--!strict
local function draw(_ctx: UiContext): ()
    if plot.begin("NoCanvas", { height = 180 }) then
        local _box, _inp = canvas.reserve("illegal", 64, 64)
        plot.finish()
    end
end
return { draw = draw }
`;

    const digitVals: number[] = [];
    for (let y = 0; y < 28; y++) {
      for (let x = 0; x < 28; x++) {
        const dx = (x - 13.5) / 10.0;
        const dy = (y - 13.5) / 10.0;
        const r = Math.hypot(dx, dy);
        const ring = Math.exp(-(((r - 0.72) / 0.18) ** 2));
        const dot = Math.exp(-((r / 0.22) ** 2)) * 0.65;
        digitVals.push(Math.min(1.0, Math.max(0.0, ring + dot)));
      }
    }
    const matrixVals = [
      15.0, 2.0, 1.0, 0.5,
      1.5, 13.0, 3.5, 1.0,
      0.5, 2.5, 14.0, 2.0,
      1.0, 0.5, 3.0, 12.5,
    ];

    const interactBlueprint: Json = {
      caliper_blueprint: 4,
      instrument: { title: 'UI Standalone Interaction' },
      panel: [{ id: 'interact', primitive: 'ui', title: 'Interaction Surface' }],
      layout: 'interact',
    };
    const interactData = ready('interact', 'ui', {
      series: {},
      tensors: {
        digit: { shape: [28, 28], dtype: 'f64', values: f64(digitVals), truncated: false },
        matrix: { shape: [4, 4], dtype: 'f64', values: f64(matrixVals), truncated: false },
      },
      tables: {},
      states: {
        pad_x: 60,
        pad_y: 48,
        pad_clicks: 0,
        pad_wheel: 0,
        pad_shift: false,
        drag_active: false,
        release_count: 0,
        outside_seen: false,
        selected_tex: -1,
        picked_cell: 0,
        thresh: 1.5,
        cell_px: -1,
        cell_py: -1,
        thresh_px: -1,
        thresh_py: -1,
        thresh_target_px: -1,
      },
      step: null,
      ui_piece: {
        id: 'interact_prog',
        title: 'Interaction Surface',
        piece: { name: 'interact_piece', version: 1, from: 'inline', hash: 'sha256:' + '3'.repeat(64) },
        state: 'ready',
        error: null,
        frame_ms: 16.0,
        params: {},
        source: interactScript,
      },
    });

    const refusalMock = standaloneUiMock('ui_canvas_in_plot', 'panel', 'Canvas In Plot', canvasInPlotScript, {}, false);
    const mock: MockApp = {
      blueprints: {
        ui_interact_standalone: interactBlueprint,
        ui_canvas_in_plot: refusalMock.blueprints.ui_canvas_in_plot,
      },
      data: {
        ui_interact_standalone: { interact: interactData },
        ui_canvas_in_plot: refusalMock.data.ui_canvas_in_plot,
      },
      requests: [],
    };
    await mockApp(page, mock, WASM);
    await page.setViewportSize({ width: 900, height: 640 });
    await openBlueprint(page, 'ui_interact_standalone');

    await page.waitForFunction(() => {
      const ui = (window as any).caliperBlueprint?.debugState()?.uiPieces?.interact?.stats;
      return Boolean(ui) && !ui.errorCard && Number(ui.frames ?? 0) >= 4 &&
        Number(ui.stateValues?.cell_px ?? -1) > 0 &&
        Number(ui.stateValues?.thresh_px ?? -1) > 0 &&
        Number(ui.stateValues?.thresh_target_px ?? -1) > Number(ui.stateValues?.thresh_px ?? -1);
    }, null, { timeout: WAIT_MS, polling: 100 });

    const initial = await waitUiStats(page, 'interact', { minFrames: 4, expectErrorCard: false }, consoleLines);
    expect(initial.errorCard).toBe(false);
    expect(initial.canvasPrimitivesDrawn).toBeGreaterThan(0);

    const padW = initial.widgets.find((w) => w.kind === 'canvas' && w.label === 'pad');
    const digitW = initial.widgets.find((w) => w.label === 'digit_img');
    const plotW = initial.widgets.find((w) => w.kind === 'plot' && w.label === 'Confusion');
    expect(padW, 'pad canvas widget reported').toBeDefined();
    expect(digitW, 'digit_img widget reported').toBeDefined();
    expect(plotW, 'Confusion plot widget reported').toBeDefined();

    const canvasBox = await page.evaluate(() => {
      const canvas = (window as any).caliperBlueprint.uiPieces.canvasOf('interact') as HTMLCanvasElement;
      const r = canvas.getBoundingClientRect();
      return { left: r.left, top: r.top, right: r.right, bottom: r.bottom };
    });
    expect(canvasBox.top).toBeGreaterThan(30);

    // 1. Drag starting inside pad canvas, moving completely outside <canvas>, and releasing outside.
    const padCenterX = canvasBox.left + padW!.rect[0] + padW!.rect[2] * 0.5;
    const padCenterY = canvasBox.top + padW!.rect[1] + padW!.rect[3] * 0.5;
    const outsideX = canvasBox.left + 20;
    const outsideY = 10;
    expect(outsideY).toBeLessThan(canvasBox.top - 10);

    await page.mouse.move(padCenterX, padCenterY);
    const beforeDrag = await waitUiStats(page, 'interact', { minFrames: initial.frames + 1, expectErrorCard: false }, consoleLines);
    await page.mouse.down();
    const whileActive = await waitUiStats(page, 'interact', {
      minFrames: beforeDrag.frames + 1,
      expectErrorCard: false,
      expectStates: { drag_active: true },
    }, consoleLines);
    expect(whileActive.stateValues.drag_active).toBe(true);

    await page.mouse.move(outsideX, outsideY, { steps: 4 });
    const whileOutside = await waitUiStats(page, 'interact', {
      minFrames: whileActive.frames + 1,
      expectErrorCard: false,
      expectStates: { drag_active: true, outside_seen: true },
    }, consoleLines);
    expect(whileOutside.stateValues.outside_seen).toBe(true);

    await page.mouse.up();
    const afterOutsideDrag = await waitUiStats(page, 'interact', {
      minFrames: whileOutside.frames + 1,
      expectErrorCard: false,
      expectStates: { drag_active: false, release_count: 1 },
    }, consoleLines);
    expect(afterOutsideDrag.stateValues.drag_active).toBe(false);
    expect(afterOutsideDrag.stateValues.release_count).toBe(1);
    expect(afterOutsideDrag.stateValues.pad_clicks).toBe(0);

    // 2. Shift-click inside pad canvas.
    const padClickX = canvasBox.left + padW!.rect[0] + 150;
    const padClickY = canvasBox.top + padW!.rect[1] + 60;
    await pacedClick(page, 'interact', padClickX, padClickY, consoleLines, { shift: true });
    const afterShiftClick = await waitUiStats(page, 'interact', {
      minFrames: afterOutsideDrag.frames + 2,
      expectErrorCard: false,
      expectStates: { pad_clicks: 1, pad_shift: true, pad_x: 150, pad_y: 60 },
    }, consoleLines);
    expect(afterShiftClick.stateValues.pad_shift).toBe(true);

    // 3. Wheel scroll over pad inside ui.scroll: pad captures wheel, outer ui.scroll does NOT scroll.
    const padTopBeforeWheel = afterShiftClick.widgets.find((w) => w.kind === 'canvas' && w.label === 'pad')!.rect[1];
    await page.mouse.wheel(0, 200);
    const afterWheel = await waitUiStats(page, 'interact', {
      minFrames: afterShiftClick.frames + 1,
      expectErrorCard: false,
      expectStates: { pad_wheel: -2 },
    }, consoleLines);
    const padTopAfterWheel = afterWheel.widgets.find((w) => w.kind === 'canvas' && w.label === 'pad')!.rect[1];
    expect(padTopAfterWheel).toBe(padTopBeforeWheel);

    // 4. Click 28x28 ui.image at center of texel (14, 10) -> selected_tex = 10 * 28 + 14 = 294.
    const digClickX = canvasBox.left + digitW!.rect[0] + 43;
    const digClickY = canvasBox.top + digitW!.rect[1] + 31;
    await pacedClick(page, 'interact', digClickX, digClickY, consoleLines);
    const afterDigit = await waitUiStats(page, 'interact', {
      minFrames: afterWheel.frames + 2,
      expectErrorCard: false,
      expectStates: { selected_tex: 294 },
    }, consoleLines);
    expect(afterDigit.stateValues.selected_tex).toBe(294);

    // 5. Click cell (row = 1, col = 2) in Confusion plot -> picked_cell = 6.
    const cellPx = Number(initial.stateValues.cell_px);
    const cellPy = Number(initial.stateValues.cell_py);
    await pacedClick(page, 'interact', canvasBox.left + cellPx, canvasBox.top + cellPy, consoleLines);
    const afterPlotClick = await waitUiStats(page, 'interact', {
      minFrames: afterDigit.frames + 2,
      expectErrorCard: false,
      expectStates: { picked_cell: 6 },
    }, consoleLines);
    expect(afterPlotClick.stateValues.picked_cell).toBe(6);

    // 6. Drag plot.drag_line_x("thresh") from x = 1.5 toward x = 2.8.
    const threshPx = Number(initial.stateValues.thresh_px);
    const threshPy = Number(initial.stateValues.thresh_py);
    const threshTargetPx = Number(initial.stateValues.thresh_target_px);
    await page.mouse.move(canvasBox.left + threshPx, canvasBox.top + threshPy);
    const beforeThreshDrag = await waitUiStats(page, 'interact', { minFrames: afterPlotClick.frames + 1, expectErrorCard: false }, consoleLines);
    await page.mouse.down();
    const threshHeld = await waitUiStats(page, 'interact', { minFrames: beforeThreshDrag.frames + 1, expectErrorCard: false }, consoleLines);
    await page.mouse.move(canvasBox.left + threshTargetPx, canvasBox.top + threshPy, { steps: 6 });
    await waitUiStats(page, 'interact', { minFrames: threshHeld.frames + 2, expectErrorCard: false }, consoleLines);
    await page.mouse.up();

    await page.waitForFunction(() => {
      const ui = (window as any).caliperBlueprint?.debugState()?.uiPieces?.interact?.stats;
      return Boolean(ui) && !ui.errorCard && Number(ui.stateValues?.thresh ?? 0) > 2.2;
    }, null, { timeout: WAIT_MS, polling: 100 });
    const afterThreshDrag = await waitUiStats(page, 'interact', { minFrames: 1, expectErrorCard: false }, consoleLines);
    expect(Number(afterThreshDrag.stateValues.thresh)).toBeGreaterThan(2.2);
    expect(afterThreshDrag.errorCard).toBe(false);

    // 7. Refusal card (program.ui_error) when canvas.reserve is called inside plot.begin.
    await openBlueprint(page, 'ui_canvas_in_plot');
    const refusal = await waitUiStats(page, 'panel', {
      minFrames: 1,
      expectErrorCard: true,
      expectCodes: [PROGRAM_UI_ERROR],
    }, consoleLines);
    expect(refusal.errorCard).toBe(true);
    expect(refusal.code).toBe(PROGRAM_UI_ERROR);

    const allowed = mock.requests.every((r) =>
      r.name === 'blueprint.get' || r.name === 'panel.data' || r.name.startsWith('GET caliper-views'),
    );
    expect(allowed, `unexpected write commands: ${JSON.stringify(mock.requests.map((r) => r.name))}`).toBe(true);
    expect(pageErrors).toEqual([]);
  });

  test('2-D vector canvas handles hit-testing, nested transforms, local_pointer drag, and invalid option refusal', async ({ page }, info) => {
    test.skip(info.project.name === 'canvas2d', 'UI pieces draw with WebGPU');
    if (!VIEWS_FILES.every((f) => fs.existsSync(path.join(WASM, f)))) {
      appSideMissing(info, `needs the WebAssembly views in ${WASM}`);
    }
    test.setTimeout(180_000);

    const pageErrors: string[] = [];
    const consoleLines: string[] = [];
    page.on('pageerror', (e) => pageErrors.push(e.message));
    page.on('console', (m) => consoleLines.push(`[${m.type()}] ${m.text()}`));

    const vectorScript = `--!strict

local dragging_knob: boolean = false

local function draw(_ctx: UiContext): ()
    local raw_kx: any = state.get("knob_x")
    local knob_x: number = if type(raw_kx) == "number" then raw_kx else 60
    local raw_ky: any = state.get("knob_y")
    local knob_y: number = if type(raw_ky) == "number" then raw_ky else 40
    local raw_sel: any = state.get("picked_shape")
    local picked_shape: string = if type(raw_sel) == "string" then raw_sel else "none"
    local raw_drags: any = state.get("drag_done")
    local drag_done: number = if type(raw_drags) == "number" then raw_drags else 0
    local raw_dx: any = state.get("drag_dx")
    local drag_dx: number = if type(raw_dx) == "number" then raw_dx else 0
    local raw_dy: any = state.get("drag_dy")
    local drag_dy: number = if type(raw_dy) == "number" then raw_dy else 0

    ui.text("Standalone Vector Surface")
    local inp = canvas.begin("vec_box", 420, 220)
    canvas.rect_filled(0, 0, 420, 220, theme.deep)

    -- Evenodd holed square: outer [20..120, 20..120], inner hole [45..95, 45..95]
    canvas.rect_filled(20, 20, 100, 100, theme.plate, { id = "back_plate" })
    canvas.begin_path()
    canvas.move_to(20, 20)
    canvas.line_to(120, 20)
    canvas.line_to(120, 120)
    canvas.line_to(20, 120)
    canvas.close_path()
    canvas.move_to(45, 45)
    canvas.line_to(95, 45)
    canvas.line_to(95, 95)
    canvas.line_to(45, 95)
    canvas.close_path()
    canvas.fill(theme.accent, { rule = "evenodd", id = "donut_ring" })

    -- Cubic & quadratic Bezier strokes + aligned text
    canvas.bezier_cubic(20, 175, 90, 130, 150, 205, 220, 175, theme.warning, 5.0, { cap = "round", join = "round", id = "bezier_c" })
    canvas.bezier_quad(240, 180, 300, 130, 380, 180, theme.status_run, 4.0, { cap = "square", join = "bevel", id = "bezier_q" })
    canvas.text(70, 70, "HOLE", theme.text, { mono = true, size = 12, align_x = 0.5, align_y = 0.5 })

    -- Translated + scaled draggable knob: local (60, 40) -> canvas (140 + 120, 20 + 80) = (260, 100)
    canvas.push_transform()
    canvas.translate(140, 20)
    canvas.scale(2.0, 2.0)
    local lp = canvas.local_pointer()
    if lp.pressed and inp.hit == "knob" then
        dragging_knob = true
    end
    if dragging_knob and lp.dragging then
        local nx = math.clamp(math.floor(lp.x + 0.5), 10, 130)
        local ny = math.clamp(math.floor(lp.y + 0.5), 10, 90)
        if nx ~= knob_x or ny ~= knob_y then
            knob_x = nx
            knob_y = ny
            state.set("knob_x", knob_x)
            state.set("knob_y", knob_y)
        end
    elseif dragging_knob and lp.released then
        dragging_knob = false
        knob_x = math.clamp(math.floor(lp.x + 0.5), 10, 130)
        knob_y = math.clamp(math.floor(lp.y + 0.5), 10, 90)
        drag_done = drag_done + 1
        drag_dx = math.floor(lp.drag_x + 0.5)
        drag_dy = math.floor(lp.drag_y + 0.5)
        state.set("knob_x", knob_x)
        state.set("knob_y", knob_y)
        state.set("drag_done", drag_done)
        state.set("drag_dx", drag_dx)
        state.set("drag_dy", drag_dy)
    end
    canvas.circle_filled(knob_x, knob_y, 12, theme.warning, { id = "knob", hit_padding = 4 })
    canvas.pop_transform()

    local live = canvas.hit()
    local done = canvas.finish()
    if live ~= done then
        error("canvas.hit() diverged from canvas.finish()")
    end
    if inp.clicked and done ~= nil then
        picked_shape = done
        state.set("picked_shape", picked_shape)
    end
    ui.text_mono(string.format("sel=%s knob=(%.0f,%.0f) done=%d d=(%.0f,%.0f)", picked_shape, knob_x, knob_y, drag_done, drag_dx, drag_dy))
end

return { draw = draw }
`;

    const badJoinScript = `--!strict
local function draw(_ctx: UiContext): ()
    canvas.begin("bad_vec", 120, 80)
    canvas.line(10, 10, 80, 40, theme.accent, 2.0, { join = "sharp" })
    canvas.finish()
end
return { draw = draw }
`;

    const vecMock = standaloneUiMock('ui_vector_standalone', 'vec', 'Vector Surface', vectorScript, {
      knob_x: 60,
      knob_y: 40,
      picked_shape: 'none',
      drag_done: 0,
      drag_dx: 0,
      drag_dy: 0,
    }, false);
    const badMock = standaloneUiMock('ui_vector_bad_join', 'panel', 'Bad Vector Opts', badJoinScript, {}, false);
    const mock: MockApp = {
      blueprints: {
        ui_vector_standalone: vecMock.blueprints.ui_vector_standalone,
        ui_vector_bad_join: badMock.blueprints.ui_vector_bad_join,
      },
      data: {
        ui_vector_standalone: vecMock.data.ui_vector_standalone,
        ui_vector_bad_join: badMock.data.ui_vector_bad_join,
      },
      requests: [],
    };

    await mockApp(page, mock, WASM);
    await page.setViewportSize({ width: 800, height: 600 });
    await openBlueprint(page, 'ui_vector_standalone');

    const init = await waitUiStats(page, 'vec', { minFrames: 3, expectErrorCard: false }, consoleLines);
    expect(init.errorCard).toBe(false);
    expect(init.canvasPrimitivesDrawn).toBeGreaterThan(0);

    const vecW = init.widgets.find((w) => w.kind === 'canvas' && w.label === 'vec_box');
    expect(vecW, 'vec_box canvas widget reported').toBeDefined();

    const cbox = await page.evaluate(() => {
      const canvas = (window as any).caliperBlueprint.uiPieces.canvasOf('vec') as HTMLCanvasElement;
      const r = canvas.getBoundingClientRect();
      return { left: r.left, top: r.top };
    });

    // 1. Click center of evenodd hole (70, 70): misses donut_ring and hits back_plate underneath.
    await pacedClick(page, 'vec', cbox.left + vecW!.rect[0] + 70, cbox.top + vecW!.rect[1] + 70, consoleLines);
    const afterHole = await waitUiStats(page, 'vec', {
      minFrames: init.frames + 2,
      expectErrorCard: false,
      expectStates: { picked_shape: 'back_plate' },
    }, consoleLines);
    expect(afterHole.stateValues.picked_shape).toBe('back_plate');

    // 2. Click on filled rim of donut_ring (30, 30): hits donut_ring.
    await pacedClick(page, 'vec', cbox.left + vecW!.rect[0] + 30, cbox.top + vecW!.rect[1] + 30, consoleLines);
    const afterRim = await waitUiStats(page, 'vec', {
      minFrames: afterHole.frames + 2,
      expectErrorCard: false,
      expectStates: { picked_shape: 'donut_ring' },
    }, consoleLines);
    expect(afterRim.stateValues.picked_shape).toBe('donut_ring');

    // 3. Drag knob inside translate(140, 20) + scale(2.0): canvas (260, 100) -> (310, 130) (+50, +30 px = +25, +15 local).
    const startX = cbox.left + vecW!.rect[0] + 260;
    const startY = cbox.top + vecW!.rect[1] + 100;
    const endX = cbox.left + vecW!.rect[0] + 310;
    const endY = cbox.top + vecW!.rect[1] + 130;

    await page.mouse.move(startX, startY);
    const hoveredKnob = await waitUiStats(page, 'vec', { minFrames: afterRim.frames + 2, expectErrorCard: false }, consoleLines);
    await page.mouse.down();
    const pressedKnob = await waitUiStats(page, 'vec', { minFrames: hoveredKnob.frames + 2, expectErrorCard: false }, consoleLines);
    await page.mouse.move(endX, endY, { steps: 5 });
    const draggedKnob = await waitUiStats(page, 'vec', {
      minFrames: pressedKnob.frames + 2,
      expectErrorCard: false,
      expectStates: { knob_x: 85, knob_y: 55 },
    }, consoleLines);
    await page.mouse.up();
    const afterKnob = await waitUiStats(page, 'vec', {
      minFrames: draggedKnob.frames + 2,
      expectErrorCard: false,
      expectStates: { knob_x: 85, knob_y: 55, drag_done: 1, drag_dx: 25, drag_dy: 15 },
    }, consoleLines);
    expect(afterKnob.stateValues.drag_done).toBe(1);
    expect(afterKnob.stateValues.drag_dx).toBe(25);
    expect(afterKnob.stateValues.drag_dy).toBe(15);

    // 4. Unknown StrokeOpts.join triggers Sternbild program.ui_error refusal card cleanly.
    await openBlueprint(page, 'ui_vector_bad_join');
    const badStats = await waitUiStats(page, 'panel', {
      minFrames: 1,
      expectErrorCard: true,
      expectCodes: [PROGRAM_UI_ERROR],
    }, consoleLines);
    expect(badStats.errorCard).toBe(true);
    expect(badStats.code).toBe(PROGRAM_UI_ERROR);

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
  test('healthy before/after click and error card match native Metal app pixels', { tag: '@nightly' }, async ({ page }, info) => {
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

    test.setTimeout(300_000);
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

    const repInteract = rep.interaction as Json;
    expect(repInteract, 'report.interaction present').toBeDefined();
    const interactPanelId = String(repInteract.panel_id ?? 'interact');
    const appInteractBefore = new Uint8Array(fs.readFileSync(path.join(APP, 'app', 'interaction_before.rgba')));
    const appInteractAfter = new Uint8Array(fs.readFileSync(path.join(APP, 'app', 'interaction_after.rgba')));
    expect(appInteractBefore.length).toBe(W * H * 4);
    expect(appInteractAfter.length).toBe(W * H * 4);

    const repVector = rep.vector as Json;
    expect(repVector, 'report.vector present').toBeDefined();
    const vectorPanelId = String(repVector.panel_id ?? 'vector');
    const appVectorBefore = new Uint8Array(fs.readFileSync(path.join(APP, 'app', 'vector_before.rgba')));
    const appVectorAfter = new Uint8Array(fs.readFileSync(path.join(APP, 'app', 'vector_after.rgba')));
    expect(appVectorBefore.length).toBe(W * H * 4);
    expect(appVectorAfter.length).toBe(W * H * 4);

    const mock: MockApp = {
      blueprints: {
        ui_parity_healthy: rep.blueprint_healthy,
        ui_parity_error: rep.blueprint_error,
        ui_parity_interaction: repInteract.blueprint,
        ui_parity_vector: repVector.blueprint,
      },
      data: {
        ui_parity_healthy: { explorer: rep.panel_data_healthy },
        ui_parity_error: { broken: rep.panel_data_error },
        ui_parity_interaction: { [interactPanelId]: repInteract.panel_data },
        ui_parity_vector: { [vectorPanelId]: repVector.panel_data },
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

    // ---- Stage 4: interaction_before ----
    await openBlueprint(page, 'ui_parity_interaction');
    await page.mouse.move(1, 1);
    const uiInteractBefore = await waitUiStats(page, interactPanelId, { minFrames: 3, expectErrorCard: false }, consoleLines);
    const shotInteractBefore = await captureComposite(page, {
      minFrames: Math.max(4, uiInteractBefore.frames + 1),
      expectErrorCard: false,
      expectClicks: null,
    }, consoleLines);

    const repInteractPanel = (repInteract.layout as Json[])[0];
    const pageInteractPanel = shotInteractBefore.state.panels.find((p: Json) => p.id === repInteractPanel.id);
    expect(pageInteractPanel, `panel ${repInteractPanel.id} present`).toBeDefined();
    expect(pageInteractPanel.rect).toEqual(repInteractPanel.rect);
    expect(shotInteractBefore.uiStats[interactPanelId].canvasPrimitivesDrawn).toBeGreaterThan(0);
    expect(shotInteractBefore.uiStats[interactPanelId].stateValues).toEqual(repInteract.before_states);

    const interactOrigin = repInteractPanel.content as { x: number; y: number };
    const browserInteractWidgets = shotInteractBefore.uiStats[interactPanelId].widgets.map((w) => ({
      kind: w.kind,
      label: w.label,
      rect: [
        Math.round(w.rect[0] + interactOrigin.x),
        Math.round(w.rect[1] + interactOrigin.y),
        Math.round(w.rect[2]),
        Math.round(w.rect[3]),
      ],
    }));
    const appInteractWidgets = (repInteract.widgets_before as Json[]).map((w) => ({
      kind: w.kind,
      label: w.label,
      rect: (w.rect as number[]).map((v) => Math.round(v)),
    }));
    expect(browserInteractWidgets).toEqual(appInteractWidgets);

    runStageComparison('interaction_before', 'parity-ui-interaction-before', appInteractBefore, shotInteractBefore);

    // ---- Stage 5: synthetic input replay -> interaction_after ----
    const interactAreaBox = await page.evaluate(() => {
      const r = document.getElementById('area')!.getBoundingClientRect();
      return { left: r.left, top: r.top, width: r.width, height: r.height };
    });
    expect([Math.round(interactAreaBox.width), Math.round(interactAreaBox.height)]).toEqual([W, H]);

    const actions = repInteract.actions as Json;
    const expectedAfter = repInteract.after_states as Json;

    // 1a. Shift-click inside pad canvas.
    const afterPadClick = await pacedClick(
      page,
      interactPanelId,
      interactAreaBox.left + Number(actions.pad_click.x),
      interactAreaBox.top + Number(actions.pad_click.y),
      consoleLines,
      { shift: Boolean(actions.pad_click.shift) },
    );
    const settledPadClick = await waitUiStats(page, interactPanelId, {
      minFrames: afterPadClick.frames + 1,
      expectErrorCard: false,
      expectStates: {
        pad_x: expectedAfter.pad_x,
        pad_y: expectedAfter.pad_y,
        pad_clicks: expectedAfter.pad_clicks,
        pad_shift: expectedAfter.pad_shift,
      },
    }, consoleLines);

    // 1b. Wheel scroll (+2.0 -> DOM deltaY = -200) over pad canvas.
    await page.mouse.move(
      interactAreaBox.left + Number(actions.pad_wheel.x),
      interactAreaBox.top + Number(actions.pad_wheel.y),
    );
    await page.mouse.wheel(0, -Math.round(Number(actions.pad_wheel.delta) * 100));
    const settledWheel = await waitUiStats(page, interactPanelId, {
      minFrames: settledPadClick.frames + 1,
      expectErrorCard: false,
      expectStates: { pad_wheel: expectedAfter.pad_wheel },
    }, consoleLines);

    // 2. Click digit_img at center of texel (14, 10).
    await pacedClick(
      page,
      interactPanelId,
      interactAreaBox.left + Number(actions.digit_click.x),
      interactAreaBox.top + Number(actions.digit_click.y),
      consoleLines,
    );
    const settledDigit = await waitUiStats(page, interactPanelId, {
      minFrames: settledWheel.frames + 1,
      expectErrorCard: false,
      expectStates: { selected_tex: expectedAfter.selected_tex },
    }, consoleLines);

    // 3. Click cell (row = 1, col = 2) in Confusion plot.
    await pacedClick(
      page,
      interactPanelId,
      interactAreaBox.left + Number(actions.plot_click.x),
      interactAreaBox.top + Number(actions.plot_click.y),
      consoleLines,
    );
    await page.mouse.move(1, 1);

    const uiInteractAfter = await waitUiStats(page, interactPanelId, {
      minFrames: settledDigit.frames + 2,
      expectErrorCard: false,
      expectStates: expectedAfter,
    }, consoleLines);
    const shotInteractAfter = await captureComposite(page, {
      minFrames: uiInteractAfter.frames + 2,
      expectErrorCard: false,
      expectClicks: null,
    }, consoleLines);

    expect(shotInteractAfter.uiStats[interactPanelId].canvasPrimitivesDrawn).toBeGreaterThan(0);
    expect(shotInteractAfter.uiStats[interactPanelId].stateValues).toEqual(expectedAfter);
    runStageComparison('interaction_after', 'parity-ui-interaction-after', appInteractAfter, shotInteractAfter);

    // ---- Stage 6: vector_before ----
    await openBlueprint(page, 'ui_parity_vector');
    await page.mouse.move(1, 1);
    const uiVectorBefore = await waitUiStats(page, vectorPanelId, { minFrames: 3, expectErrorCard: false }, consoleLines);
    const shotVectorBefore = await captureComposite(page, {
      minFrames: Math.max(4, uiVectorBefore.frames + 1),
      expectErrorCard: false,
      expectClicks: null,
    }, consoleLines);

    const repVectorPanel = (repVector.layout as Json[])[0];
    const pageVectorPanel = shotVectorBefore.state.panels.find((p: Json) => p.id === repVectorPanel.id);
    expect(pageVectorPanel, `panel ${repVectorPanel.id} present`).toBeDefined();
    expect(pageVectorPanel.rect).toEqual(repVectorPanel.rect);
    expect(shotVectorBefore.uiStats[vectorPanelId].canvasPrimitivesDrawn).toBeGreaterThan(0);
    expect(shotVectorBefore.uiStats[vectorPanelId].stateValues).toEqual(repVector.before_states);

    const vectorOrigin = repVectorPanel.content as { x: number; y: number };
    const browserVectorWidgets = shotVectorBefore.uiStats[vectorPanelId].widgets.map((w) => ({
      kind: w.kind,
      label: w.label,
      rect: [
        Math.round(w.rect[0] + vectorOrigin.x),
        Math.round(w.rect[1] + vectorOrigin.y),
        Math.round(w.rect[2]),
        Math.round(w.rect[3]),
      ],
    }));
    const appVectorWidgets = (repVector.widgets_before as Json[]).map((w) => ({
      kind: w.kind,
      label: w.label,
      rect: (w.rect as number[]).map((v) => Math.round(v)),
    }));
    expect(browserVectorWidgets).toEqual(appVectorWidgets);

    runStageComparison('vector_before', 'parity-ui-vector-before', appVectorBefore, shotVectorBefore);

    // ---- Stage 7: vector hit-test click + transformed local_pointer drag -> vector_after ----
    const vectorAreaBox = await page.evaluate(() => {
      const r = document.getElementById('area')!.getBoundingClientRect();
      return { left: r.left, top: r.top, width: r.width, height: r.height };
    });
    expect([Math.round(vectorAreaBox.width), Math.round(vectorAreaBox.height)]).toEqual([W, H]);

    const vecActions = repVector.actions as Json;
    const expectedVecAfter = repVector.after_states as Json;

    // 1. Click oval_b.
    const afterOvalClick = await pacedClick(
      page,
      vectorPanelId,
      vectorAreaBox.left + Number(vecActions.oval_click.x),
      vectorAreaBox.top + Number(vecActions.oval_click.y),
      consoleLines,
    );
    const settledOval = await waitUiStats(page, vectorPanelId, {
      minFrames: afterOvalClick.frames + 1,
      expectErrorCard: false,
      expectStates: { selected_id: expectedVecAfter.selected_id },
    }, consoleLines);

    // 2. Hover drag_handle so inp.hit caches "drag_handle", press, drag (+60, +30 px = +30, +15 local), release.
    const hStartX = vectorAreaBox.left + Number(vecActions.handle_drag.start_x);
    const hStartY = vectorAreaBox.top + Number(vecActions.handle_drag.start_y);
    const hEndX = vectorAreaBox.left + Number(vecActions.handle_drag.end_x);
    const hEndY = vectorAreaBox.top + Number(vecActions.handle_drag.end_y);

    await page.mouse.move(hStartX, hStartY);
    const hoveredHandle = await waitUiStats(page, vectorPanelId, {
      minFrames: settledOval.frames + 2,
      expectErrorCard: false,
    }, consoleLines);
    await page.mouse.down();
    const pressedHandle = await waitUiStats(page, vectorPanelId, {
      minFrames: hoveredHandle.frames + 2,
      expectErrorCard: false,
    }, consoleLines);
    await page.mouse.move(hEndX, hEndY, { steps: 5 });
    const draggedHandle = await waitUiStats(page, vectorPanelId, {
      minFrames: pressedHandle.frames + 2,
      expectErrorCard: false,
      expectStates: {
        handle_x: expectedVecAfter.handle_x,
        handle_y: expectedVecAfter.handle_y,
      },
    }, consoleLines);
    await page.mouse.up();
    const releasedHandle = await waitUiStats(page, vectorPanelId, {
      minFrames: draggedHandle.frames + 2,
      expectErrorCard: false,
      expectStates: expectedVecAfter,
    }, consoleLines);
    await page.mouse.move(1, 1);

    const uiVectorAfter = await waitUiStats(page, vectorPanelId, {
      minFrames: releasedHandle.frames + 2,
      expectErrorCard: false,
      expectStates: expectedVecAfter,
    }, consoleLines);
    const shotVectorAfter = await captureComposite(page, {
      minFrames: uiVectorAfter.frames + 2,
      expectErrorCard: false,
      expectClicks: null,
    }, consoleLines);

    expect(shotVectorAfter.uiStats[vectorPanelId].canvasPrimitivesDrawn).toBeGreaterThan(0);
    expect(shotVectorAfter.uiStats[vectorPanelId].stateValues).toEqual(expectedVecAfter);
    runStageComparison('vector_after', 'parity-ui-vector-after', appVectorAfter, shotVectorAfter);

    // Viewer isolation: zero write commands sent to the mock server.
    expect(
      mock.requests.every((r) => r.name === 'blueprint.get' || r.name === 'panel.data' || r.name.startsWith('GET caliper-views')),
      `unexpected requests: ${JSON.stringify(mock.requests.map((r) => r.name))}`,
    ).toBe(true);
    expect(pageErrors).toEqual([]);
  });
});
