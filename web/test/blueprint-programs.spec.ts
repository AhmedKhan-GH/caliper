// The programs of the blueprint page on the recorded MNIST dashboard (tests/draw_parity/dashboard), against the mock of
// the app: a click on a column of the digit ring picks it in the WebAssembly views and the page gets the item's
// fields, as the app's pick event carries them; the panel's `select` writes the digit into the page's own copy of the
// state, the probe grid's program, whose params read that state and the ring's selection, takes the new values, and
// the picked column draws highlighted, because the linked selection reaches the programs. Nothing goes to the app: the
// viewer may not run state.set or selection.set, so the selection stays in the page. The programs' text tables give
// their labels, and a panel's view_camera starts the scene's camera as in the app. Needs WebGPU.

import { test, expect, type JSHandle, type Page } from '@playwright/test';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { mockApp, openBlueprint, ready, VIEWS_FILES, type Json, type MockApp } from './blueprint-mock.js';
import { REPO } from './util.js';

const WASM = process.env.CALIPER_WASM_DIR ?? path.join(REPO, 'python', 'caliper', '_web');
const FIXTURE = path.join(REPO, 'tests', 'draw_parity', 'dashboard');
const INSTRUMENT_ID = 'mnist_parity';

test.beforeEach(({}, info) => test.skip(info.project.name === 'canvas2d', 'the programs draw with WebGPU, which the canvas2d project disables'));
test.skip(!VIEWS_FILES.every((f) => fs.existsSync(path.join(WASM, f))), `needs the WebAssembly views in ${WASM}`);
test.skip(!fs.existsSync(path.join(FIXTURE, 'blueprint.json')), 'needs the recording in tests/draw_parity/dashboard');

/** The recorded dashboard against the mock of the app, with `change` applied to its blueprint first. */
async function openRecorded(page: Page, change?: (blueprint: Json) => void): Promise<{ blueprint: Json; app: MockApp }> {
  const blueprint = JSON.parse(fs.readFileSync(path.join(FIXTURE, 'blueprint.json'), 'utf8')) as Json;
  change?.(blueprint);
  const data: Record<string, Json> = {};
  for (const f of fs.readdirSync(path.join(FIXTURE, 'panels')))
    if (f.endsWith('.json')) data[f.slice(0, -5)] = JSON.parse(fs.readFileSync(path.join(FIXTURE, 'panels', f), 'utf8'));
  const app: MockApp = { blueprints: { [INSTRUMENT_ID]: blueprint }, data: { [INSTRUMENT_ID]: data }, requests: [] };
  await mockApp(page, app, WASM);
  await page.setViewportSize({ width: 1280, height: 800 });
  await openBlueprint(page, INSTRUMENT_ID);
  await page.waitForFunction(() => {
    const s = (window as any).caliperBlueprint?.debugState();
    const mounts = s ? Object.values(s.programs) as any[] : [];
    return mounts.length === 2 && mounts.every((m) => m.mounted && m.programs.every((p: any) => p.module === 'running' && p.frames >= 1));
  }, null, { timeout: 60_000, polling: 100 });
  return { blueprint, app };
}

interface PixelCapture {
  w: number;
  h: number;
  px: Uint8ClampedArray;
  programs: { id: string; state: string; code: string; message: string }[];
}

/** A panel's RGBA bytes, read two frames on and kept in the page. The caller disposes the handle. */
async function pixels(page: Page, panel: string): Promise<JSHandle<PixelCapture>> {
  const capture = await page.evaluateHandle((id) => new Promise<PixelCapture>((done) => {
    const views = (window as any).caliperBlueprint.programs;
    const c = views.canvasOf(id) as HTMLCanvasElement;
    const original = window.requestAnimationFrame.bind(window);
    original(() => original(() => {
      const probe = document.createElement('canvas');
      probe.width = c.width;
      probe.height = c.height;
      const g = probe.getContext('2d', { willReadFrequently: true })!;
      g.drawImage(c, 0, 0);
      const raw = views.mounts.get(id)?.handle?.stats?.programs ?? [];
      // Pixel buffers stay in the page. The tests return only coordinates, counters, and state.
      done({ w: c.width, h: c.height, px: g.getImageData(0, 0, c.width, c.height).data,
        programs: typeof raw === 'string' ? JSON.parse(raw) : raw });
    }));
  }), panel);
  try {
    const programs = await capture.evaluate((image) => image.programs);
    expect(programs.length, `${panel}: programs at capture`).toBeGreaterThan(0);
    for (const program of programs)
      expect(program, `${panel}: ${JSON.stringify(program)}`).toMatchObject({ state: 'running', code: '' });
    return capture;
  } catch (error) {
    await capture.dispose();
    throw error;
  }
}

/** A number of the module's stats of a panel. */
function stat(page: Page, panel: string, name: string): Promise<unknown> {
  return page.evaluate(([id, n]) => (window as any).caliperBlueprint.programs.mounts.get(id)?.handle?.stats?.[n], [panel, name]);
}

test('a pick of a digit column gives its fields, writes the page own state, highlights the column and sends nothing to the app', async ({ page }) => {
  test.setTimeout(120_000);
  const { app } = await openRecorded(page);

  // The programs' text tables give their labels: the ring's digits and the grid's predictions, drawn over each scene.
  const labels = async (panel: string) => {
    const t = await stat(page, panel, 'pageLabels');
    return typeof t === 'string' ? (JSON.parse(t) as [string, number, number, number, number][]).map((l) => l[0]) : [];
  };
  await expect.poll(async () => (await labels('digits')).length, { timeout: 10_000 }).toBeGreaterThan(0);
  await expect.poll(async () => (await labels('samples')).length, { timeout: 10_000 }).toBeGreaterThan(0);
  expect(await labels('digits')).toContain('Digit 0');

  // Wait for column pixels as well as the program state, then keep that image as the baseline.
  // Coloured pixels of the columns (not the white digit labels), at most 24 at least 12 pixels apart.
  let before: JSHandle<PixelCapture> | undefined;
  let chosen: [number, number][] = [];
  let size = { w: 0, h: 0 };
  try {
    await expect.poll(async () => {
      const image = await pixels(page, 'digits');
      let keep = false;
      try {
        const candidates = await image.evaluate((before) => {
          const all: [number, number, number][] = [];
          for (let y = 0; y < before.h; y += 2)
            for (let x = 0; x < before.w; x += 2) {
              const i = 4 * (y * before.w + x), d = before.px;
              const mx = Math.max(d[i], d[i + 1], d[i + 2]), mn = Math.min(d[i], d[i + 1], d[i + 2]);
              if (mx - mn > 50 && mx > 120) all.push([2 * mx - mn, x, y]);
            }
          all.sort((a, b) => b[0] - a[0]);
          const chosen: [number, number][] = [];
          for (const [, x, y] of all) {
            if (chosen.some((q) => Math.abs(q[0] - x) < 12 && Math.abs(q[1] - y) < 12)) continue;
            chosen.push([x, y]);
            if (chosen.length >= 24) break;
          }
          return { chosen, w: before.w, h: before.h };
        });
        if (candidates.chosen.length > 0) {
          before = image;
          chosen = candidates.chosen;
          size = { w: candidates.w, h: candidates.h };
          keep = true;
        }
        return candidates.chosen.length;
      } finally {
        if (!keep) await image.dispose();
      }
    }, { timeout: 10_000, message: 'the digits canvas contains its rendered columns' }).toBeGreaterThan(0);
    if (!before) throw new Error('no baseline capture of the rendered columns');
    const baseline = before;
    // From the canvas's pixels to the page's CSS pixels, through the device pixel ratio of the canvas.
    const box = await page.evaluate(() => {
      const r = ((window as any).caliperBlueprint.programs.canvasOf('digits') as HTMLCanvasElement).getBoundingClientRect();
      return { left: r.left, top: r.top, width: r.width, height: r.height };
    });
    let picked = false;
    for (const [x, y] of chosen) {
      await page.mouse.click(box.left + (x + 0.5) * box.width / size.w, box.top + (y + 0.5) * box.height / size.h);
      picked = await page.waitForFunction(() => (window as any).caliperBlueprint.debugState().picks.length > 0, null, { timeout: 3000 })
        .then(() => true, () => false);
      if (picked) break;
    }
    if (!picked) {
      const stats = await page.evaluate(() => {
        const s = (window as any).caliperBlueprint.programs.mounts.get('digits')?.handle?.stats ?? {};
        return { inputPointer: s.inputPointer, inputButtons: s.inputButtons, pageEvents: s.pageEvents, pageLastEvent: s.pageLastEvent,
          gfxErrors: s.gfxErrors };
      });
      throw new Error(`no pick from ${chosen.length} clicks on the columns; the digits module counted ${JSON.stringify(stats)}`);
    }
    const s = await page.evaluate(() => (window as any).caliperBlueprint.debugState());
    for (const panel of ['digits', 'samples'])
      for (const program of s.programs[panel].programs)
        expect(program, `${panel}: ${JSON.stringify(program)}`).toMatchObject({ module: 'running', code: '' });
    const pick = s.picks.at(-1);
    expect(pick.panel).toBe('digits');
    expect(pick.detail.program).toBe('digit_bars');
    // The item's fields, as the piece's pick names them.
    for (const f of ['digit', 'total', 'correct', 'errors', 'has_errors', 'accuracy', 'mean_conf'])
      expect(typeof pick.detail.fields[f]).toBe('number');
    // The panel's select writes the digit into the page's own state, and the probe grid's params follow the pick.
    expect(s.localState.digit).toBe(pick.detail.fields.digit);
    expect(s.programs.digits.pick.item).toBe(pick.detail.item);
    await expect.poll(async () => {
      const d = await page.evaluate(() => (window as any).caliperBlueprint.debugState().programs.samples.programs[0].params);
      return d && [d.page, d.only_errors];
    }, { timeout: 5000 }).toEqual([pick.detail.fields.digit, pick.detail.fields.has_errors]);

    // The picked column draws highlighted: the selection reaches the ring's program, and only the highlight changes
    // its picture (its data and params stay), in the warm gold colour of the piece's selected columns.
    let changed = 0, warm = 0;
    await expect.poll(async () => {
      const after = await pixels(page, 'digits');
      try {
        const count = await after.evaluate((after, before) => {
          let changed = 0, warm = 0;
          for (let i = 0; i < after.px.length; i += 4) {
            const d = Math.max(Math.abs(after.px[i] - before.px[i]), Math.abs(after.px[i + 1] - before.px[i + 1]),
              Math.abs(after.px[i + 2] - before.px[i + 2]));
            if (d <= 24) continue;
            ++changed;
            if (after.px[i] >= 200 && after.px[i + 1] >= 170 && after.px[i] - after.px[i + 2] >= 30) ++warm;
          }
          return { changed, warm };
        }, baseline);
        changed = count.changed;
        warm = count.warm;
        return warm;
      } finally {
        await after.dispose();
      }
    }, { timeout: 5000, message: 'the picked column is drawn in its highlight colour' }).toBeGreaterThan(20);
    console.log(`pick: item ${pick.detail.item} digit ${pick.detail.fields.digit} errors ${pick.detail.fields.errors}; ` +
      `highlight: ${changed} pixels changed, ${warm} in the highlight colour`);

    // Nothing went to the app but reads.
    expect(app.requests.every((r) => r.name === 'blueprint.get' || r.name === 'panel.data' || r.name.startsWith('GET caliper-views'))).toBe(true);
  } finally {
    await before?.dispose();
  }
});

test('a panel view_camera starts the scene camera with its angles, target and distance, as in the app', async ({ page }) => {
  test.setTimeout(120_000);
  await openRecorded(page, (blueprint) => {
    const digits = blueprint.panel.find((p: Json) => p.id === 'digits');
    digits.options.view_camera = { azimuth: 40, elevation: 25, target: [0.5, 1, -0.5], distance: 7 };
  });
  await expect.poll(async () => {
    const o = await stat(page, 'digits', 'pageOrbit');
    return typeof o === 'string' ? JSON.parse(o) : null;
  }, { timeout: 10_000 }).not.toBeNull();
  const orbit = JSON.parse(await stat(page, 'digits', 'pageOrbit') as string) as number[];
  const deg = Math.PI / 180;
  expect(orbit.slice(0, 4)).toEqual([0.5, 1, -0.5, 7]);
  expect(orbit[4]).toBeCloseTo(40 * deg, 9);
  expect(orbit[5]).toBeCloseTo(25 * deg, 9);
});

test('removing the last program hides its canvas and clears its resources', async ({ page }) => {
  const { app } = await openRecorded(page);
  const panels = app.data[INSTRUMENT_ID];
  const original = panels.digits;
  panels.digits = { ...original, version: 'empty-programs', data: { ...original.data, programs: [] } };
  await page.waitForFunction(() => {
    const views = (window as any).caliperBlueprint.programs;
    const mount = views.mounts.get('digits');
    return mount && !views.has('digits') && mount.fed.size === 0 && mount.versions.size === 0 &&
      mount.box.style.display === 'none';
  });
  panels.digits = { ...original, version: 'restored-programs' };
  await page.waitForFunction(() => {
    const views = (window as any).caliperBlueprint.programs;
    const mount = views.mounts.get('digits');
    const programs = (window as any).caliperBlueprint.debugState().programs.digits.programs;
    return views.has('digits') && mount.box.style.display === 'block' &&
      programs.length > 0 && programs.every((p: any) => p.module === 'running' && p.frames >= 1);
  });
});

test('a resource replacement at the same step changes the dashboard pixels', async ({ page }) => {
  const { app } = await openRecorded(page);
  const before = await pixels(page, 'samples');
  try {
    const changed = structuredClone(app.data[INSTRUMENT_ID].samples);
    const resource = changed.data.programs[0].resources.find((r: Json) => r.resource === 'atlas');
    const bytes = Buffer.from(resource.base64, 'base64');
    for (let offset = 0; offset < bytes.length; offset += 4) {
      bytes[offset] = 255 - bytes[offset];
      bytes[offset + 1] = 255 - bytes[offset + 1];
      bytes[offset + 2] = 255 - bytes[offset + 2];
    }
    resource.base64 = bytes.toString('base64');
    resource.version = 'replacement-at-current-step';
    changed.version = 'replacement-panel';
    app.data[INSTRUMENT_ID].samples = changed;
    await expect.poll(async () => {
      const after = await pixels(page, 'samples');
      try {
        return await after.evaluate((after, before) => {
          let changedPixels = 0;
          for (let i = 0; i < after.px.length; i += 4)
            if (Math.abs(after.px[i] - before.px[i]) + Math.abs(after.px[i + 1] - before.px[i + 1]) +
                Math.abs(after.px[i + 2] - before.px[i + 2]) > 30) ++changedPixels;
          return changedPixels;
        }, before);
      } finally {
        await after.dispose();
      }
    }, { timeout: 10_000 }).toBeGreaterThan(100);
  } finally {
    await before.dispose();
  }
});

// ---- Continuous Channel: page-local state.set -> WGSL params and cursor scrubbing ----

const CHANNEL_PROBE_MANIFEST = {
  draw: {
    camera: 'pan_zoom',
    passes: [
      {
        blend: 'opaque',
        depth: 'none',
        fragment: 'quad_fs',
        kind: 'render',
        vertex: 'quad_vs',
        vertices: 6,
      },
    ],
  },
  name: 'channel_probe',
  params: [
    { default: 0.5, max: 1, min: 0, name: 'gain' },
    { max: 1, min: 0, name: 'invert', type: 'u32' },
  ],
  resources: [
    { count: 1, element: 'vec4<f32>', id: 'swatch', keep: 16, kind: 'buffer' },
  ],
  version: 1,
};

const CHANNEL_PROBE_DRAW_WGSL = `struct QuadOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn quad_vs(@builtin(vertex_index) v: u32) -> QuadOut {
    var pos = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0),
    );
    var uvs = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 1.0),
    );
    var out: QuadOut;
    out.position = vec4<f32>(pos[min(v, 5u)], 0.0, 1.0);
    out.uv = uvs[min(v, 5u)];
    return out;
}

@fragment
fn quad_fs(in: QuadOut) -> @location(0) vec4<f32> {
    if (in.uv.x < 0.5) {
        var rgb = swatch[0].rgb * params.gain;
        if (params.invert != 0u) {
            rgb = vec3<f32>(1.0, 1.0, 1.0) - rgb;
        }
        return vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }
    let cur = clamp(f32(caliper_view.step.x) / 40.0, 0.0, 1.0);
    let res = clamp(f32(caliper_view.step.z) / 40.0, 0.0, 1.0);
    let live = select(0.0, 1.0, caliper_view.step.w != 0u);
    return vec4<f32>(cur, res, live, 1.0);
}
`;

function channelPieceHash(manifest: Json, drawWgsl: string): string {
  const canonical = JSON.stringify(manifest);
  const body = `caliper-piece/1\n${canonical}\n--- draw.wgsl ${Buffer.byteLength(drawWgsl, 'utf8')}\n${drawWgsl}`;
  return `sha256:${createHash('sha256').update(body, 'utf8').digest('hex')}`;
}

function swatchResource(step: number, rgba: [number, number, number, number], version: string): Json {
  const bytes = Buffer.from(new Float32Array(rgba).buffer);
  return {
    resource: 'swatch',
    step,
    version,
    count: 1,
    stride: 16,
    width: 0,
    height: 0,
    format: '',
    elements: null,
    base64: bytes.toString('base64'),
  };
}

async function sampleSceneRgb(page: Page, panel: string, fracX: number, fracY: number): Promise<[number, number, number]> {
  const cap = await pixels(page, panel);
  try {
    return await cap.evaluate((img, [fx, fy]) => {
      const x = Math.max(0, Math.min(img.w - 1, Math.floor(img.w * fx)));
      const y = Math.max(0, Math.min(img.h - 1, Math.floor(img.h * fy)));
      const i = 4 * (y * img.w + x);
      return [img.px[i], img.px[i + 1], img.px[i + 2]] as [number, number, number];
    }, [fracX, fracY] as [number, number]);
  } finally {
    await cap.dispose();
  }
}

async function clickUiWidget(page: Page, panel: string, label: string): Promise<void> {
  const target = await page.evaluate(([panelId, widgetLabel]) => {
    const bp = (window as any).caliperBlueprint;
    const stats = bp.debugState().uiPieces[panelId]?.stats;
    const w = stats?.widgets?.find((item: any) => item.label === widgetLabel);
    const canvas = bp.uiPieces.canvasOf(panelId) as HTMLCanvasElement | null;
    if (!w || !canvas) return null;
    const r = canvas.getBoundingClientRect();
    return { x: r.left + w.rect[0] + w.rect[2] * 0.5, y: r.top + w.rect[1] + w.rect[3] * 0.5 };
  }, [panel, label] as [string, string]);
  expect(target, `widget "${label}" in UI panel "${panel}"`).not.toBeNull();
  await page.mouse.click(target!.x, target!.y, { delay: 40 });
  await page.mouse.move(1, 1);
}

test('page-local UI state.set updates WGSL numeric and boolean params on the next frame with zero HTTP writes', async ({ page }) => {
  test.setTimeout(120_000);
  const pageErrors: string[] = [];
  page.on('pageerror', (e) => pageErrors.push(e.message));

  const drawHash = channelPieceHash(CHANNEL_PROBE_MANIFEST, CHANNEL_PROBE_DRAW_WGSL);
  const uiScript = `--!strict
local function draw(_ctx: UiContext): ()
    local raw_gain = state.get("gain")
    local g = if type(raw_gain) == "number" then raw_gain else 0.5
    local raw_inv = state.get("invert")
    local inv = if type(raw_inv) == "boolean" then raw_inv else false
    ui.text_mono(string.format("gain=%.2f inv=%s", g, tostring(inv)))
    if ui.button("Max Gain", 140, 28) then
        state.set("gain", 1.0)
    end
    if ui.button("Invert On", 140, 28) then
        state.set("invert", true)
    end
end
return { draw = draw }
`;

  const instId = 'channel_state_params';
  const blueprint: Json = {
    caliper_blueprint: 4,
    instrument: { title: 'Continuous State to WGSL Params' },
    state: [
      { id: 'gain', type: 'number', default: 0.5, min: 0.0, max: 1.0 },
      { id: 'invert', type: 'boolean', default: false },
    ],
    panel: [
      { id: 'ctrl', primitive: 'ui', title: 'Controls' },
      { id: 'view', primitive: 'scene', title: 'Scene' },
    ],
    program: [
      {
        id: 'ctrl_prog',
        panel: 'ctrl',
        piece: { name: 'state_ctrl', version: 1, from: 'inline', hash: 'sha256:' + 'a'.repeat(64) },
      },
      {
        id: 'probe',
        panel: 'view',
        piece: { name: 'channel_probe', version: 1, from: 'inline', hash: drawHash },
        params: {
          gain: { state: 'gain', default: 0.5 },
          invert: { state: 'invert', default: 0 },
        },
      },
    ],
    layout: { split: 'horizontal', ratio: 0.4, children: ['ctrl', 'view'] },
  };

  const ctrlData = ready('ctrl', 'ui', {
    series: {},
    tensors: {},
    tables: {},
    states: { gain: 0.5, invert: false },
    step: 10,
    cursor_info: { step: 10, first: 10, latest: 10, live: true, playing: false, speed: 10, has_history: true, steps: [10] },
    ui_piece: {
      id: 'ctrl_prog',
      title: 'Controls',
      piece: { name: 'state_ctrl', version: 1, from: 'inline', hash: 'sha256:' + 'a'.repeat(64) },
      state: 'ready',
      error: null,
      frame_ms: 16.0,
      params: {},
      source: uiScript,
      resources: {},
      selections: {},
    },
  });

  const viewData = ready('view', 'scene', {
    scene: null,
    cursor_info: { step: 10, first: 10, latest: 10, live: true, playing: false, speed: 10, has_history: true, steps: [10] },
    programs: [
      {
        id: 'probe',
        title: 'Channel Probe',
        piece: { name: 'channel_probe', version: 1, from: 'inline' },
        state: 'ready',
        error: null,
        params: { gain: 0.5, invert: 0 },
        instance: {
          op: 'set',
          id: 'probe',
          piece: { name: 'channel_probe', version: 1, hash: drawHash, from: 'inline' },
          manifest: CHANNEL_PROBE_MANIFEST,
          bind: {},
          params: { gain: 0.5, invert: 0 },
          panel: 'view',
          segments: [],
          common: '',
          draw: CHANNEL_PROBE_DRAW_WGSL,
        },
        resources: [swatchResource(10, [1.0, 0.0, 0.0, 1.0], 'v10')],
      },
    ],
  });

  const app: MockApp = {
    blueprints: { [instId]: blueprint },
    data: { [instId]: { ctrl: ctrlData, view: viewData } },
    requests: [],
  };
  await mockApp(page, app, WASM);
  await page.setViewportSize({ width: 960, height: 540 });
  await openBlueprint(page, instId);

  await page.waitForFunction(() => {
    const s = (window as any).caliperBlueprint?.debugState();
    const ui = s?.uiPieces?.ctrl?.stats;
    const prog = s?.programs?.view?.programs?.[0];
    return Boolean(ui) && ui.state === 'ready' && !ui.errorCard && ui.frames >= 2 &&
      Boolean(prog) && prog.module === 'running' && prog.frames >= 2;
  }, null, { timeout: 60_000, polling: 100 });

  // Initial: red * 0.5 => (~128, 0, 0).
  await expect.poll(async () => sampleSceneRgb(page, 'view', 0.25, 0.5), { timeout: 10_000 })
    .toEqual([expect.any(Number), expect.any(Number), expect.any(Number)]);
  const rgb0 = await sampleSceneRgb(page, 'view', 0.25, 0.5);
  expect(rgb0[0]).toBeGreaterThan(100);
  expect(rgb0[0]).toBeLessThan(160);
  expect(rgb0[1]).toBeLessThan(15);
  expect(rgb0[2]).toBeLessThan(15);

  // 1. Click "Max Gain" -> state.set("gain", 1.0) updates WGSL params.gain to 1.0 on the next animation frame.
  await clickUiWidget(page, 'ctrl', 'Max Gain');
  await page.waitForFunction(() => {
    const s = (window as any).caliperBlueprint?.debugState();
    return s?.localState?.gain === 1 && s?.programs?.view?.programs?.[0]?.params?.gain === 1;
  }, null, { timeout: 10_000, polling: 50 });

  const rgbGain = await sampleSceneRgb(page, 'view', 0.25, 0.5);
  expect(rgbGain[0]).toBeGreaterThan(235);
  expect(rgbGain[1]).toBeLessThan(15);
  expect(rgbGain[2]).toBeLessThan(15);

  // 2. Click "Invert On" -> boolean state.set("invert", true) converts to 1 and flips red -> cyan (~0, 255, 255).
  await clickUiWidget(page, 'ctrl', 'Invert On');
  await page.waitForFunction(() => {
    const s = (window as any).caliperBlueprint?.debugState();
    return s?.localState?.invert === true && s?.programs?.view?.programs?.[0]?.params?.invert === 1;
  }, null, { timeout: 10_000, polling: 50 });

  const rgbInv = await sampleSceneRgb(page, 'view', 0.25, 0.5);
  expect(rgbInv[0]).toBeLessThan(15);
  expect(rgbInv[1]).toBeGreaterThan(235);
  expect(rgbInv[2]).toBeGreaterThan(235);

  // Zero HTTP write commands sent to server (only viewer reads and WASM asset fetches).
  expect(app.requests.every((r) =>
    r.name === 'blueprint.get' || r.name === 'panel.data' || r.name.startsWith('GET caliper-views'),
  ), `unexpected requests: ${JSON.stringify(app.requests.map((r) => r.name))}`).toBe(true);
  expect(pageErrors).toEqual([]);
});

test('page-local UI cursor.set, cursor.step, and cursor.follow scrub WebPrograms kept steps with zero HTTP writes', async ({ page }) => {
  test.setTimeout(120_000);
  const pageErrors: string[] = [];
  page.on('pageerror', (e) => pageErrors.push(e.message));

  const drawHash = channelPieceHash(CHANNEL_PROBE_MANIFEST, CHANNEL_PROBE_DRAW_WGSL);
  const scrubUiScript = `--!strict
local function draw(_ctx: UiContext): ()
    local cur = cursor.get()
    if not cur.has_history or cur.first ~= 10 or cur.latest ~= 30 or #cur.steps ~= 3 then
        error(string.format("unexpected cursor info first=%d latest=%d len=%d", cur.first, cur.latest, #cur.steps))
    end
    ui.text_mono(string.format("step=%d live=%s", cur.step, tostring(cur.live)))
    if ui.button("Step 10", 120, 26) then
        cursor.set(10)
    end
    if ui.button("Step +1", 120, 26) then
        cursor.step(1)
    end
    if ui.button("Follow Live", 120, 26) then
        cursor.follow()
    end
end
return { draw = draw }
`;

  const mirrorUiScript = `--!strict
local function draw(_ctx: UiContext): ()
    local cur = cursor.get()
    ui.text_mono(string.format("mirror step=%d live=%s", cur.step, tostring(cur.live)))
end
return { draw = draw }
`;

  const instId = 'channel_cursor_scrub';
  const cursorInfo = {
    step: 30,
    first: 10,
    latest: 30,
    live: true,
    playing: false,
    speed: 10,
    has_history: true,
    steps: [10, 20, 30],
  };

  const blueprint: Json = {
    caliper_blueprint: 4,
    instrument: { title: 'Continuous Cursor Scrubbing' },
    panel: [
      { id: 'scrubber', primitive: 'ui', title: 'Scrubber' },
      { id: 'mirror', primitive: 'ui', title: 'Mirror' },
      { id: 'view', primitive: 'scene', title: 'Scene' },
    ],
    program: [
      {
        id: 'scrub_prog',
        panel: 'scrubber',
        piece: { name: 'cursor_scrub', version: 1, from: 'inline', hash: 'sha256:' + 'b'.repeat(64) },
      },
      {
        id: 'mirror_prog',
        panel: 'mirror',
        piece: { name: 'cursor_mirror', version: 1, from: 'inline', hash: 'sha256:' + 'c'.repeat(64) },
      },
      {
        id: 'probe',
        panel: 'view',
        piece: { name: 'channel_probe', version: 1, from: 'inline', hash: drawHash },
        params: { gain: 1.0, invert: 0 },
      },
    ],
    layout: {
      split: 'horizontal',
      ratio: 0.45,
      children: [
        { split: 'vertical', ratio: 0.65, children: ['scrubber', 'mirror'] },
        'view',
      ],
    },
  };

  const scrubberData = ready('scrubber', 'ui', {
    series: {},
    tensors: {},
    tables: {},
    states: {},
    step: 30,
    cursor_info: cursorInfo,
    ui_piece: {
      id: 'scrub_prog',
      title: 'Scrubber',
      piece: { name: 'cursor_scrub', version: 1, from: 'inline', hash: 'sha256:' + 'b'.repeat(64) },
      state: 'ready',
      error: null,
      frame_ms: 16.0,
      params: {},
      source: scrubUiScript,
      resources: {},
      selections: {},
    },
  });

  const mirrorData = ready('mirror', 'ui', {
    series: {},
    tensors: {},
    tables: {},
    states: {},
    step: 30,
    cursor_info: cursorInfo,
    ui_piece: {
      id: 'mirror_prog',
      title: 'Mirror',
      piece: { name: 'cursor_mirror', version: 1, from: 'inline', hash: 'sha256:' + 'c'.repeat(64) },
      state: 'ready',
      error: null,
      frame_ms: 16.0,
      params: {},
      source: mirrorUiScript,
      resources: {},
      selections: {},
    },
  });

  // Step 10 = red, step 20 = green, step 30 = blue.
  const viewData = ready('view', 'scene', {
    scene: null,
    cursor_info: cursorInfo,
    programs: [
      {
        id: 'probe',
        title: 'Channel Probe',
        piece: { name: 'channel_probe', version: 1, from: 'inline' },
        state: 'ready',
        error: null,
        params: { gain: 1.0, invert: 0 },
        instance: {
          op: 'set',
          id: 'probe',
          piece: { name: 'channel_probe', version: 1, hash: drawHash, from: 'inline' },
          manifest: CHANNEL_PROBE_MANIFEST,
          bind: {},
          params: { gain: 1.0, invert: 0 },
          panel: 'view',
          segments: [],
          common: '',
          draw: CHANNEL_PROBE_DRAW_WGSL,
        },
        resources: [
          swatchResource(10, [1.0, 0.0, 0.0, 1.0], 'v10'),
          swatchResource(20, [0.0, 1.0, 0.0, 1.0], 'v20'),
          swatchResource(30, [0.0, 0.0, 1.0, 1.0], 'v30'),
        ],
      },
    ],
  });

  const app: MockApp = {
    blueprints: { [instId]: blueprint },
    data: { [instId]: { scrubber: scrubberData, mirror: mirrorData, view: viewData } },
    requests: [],
  };
  await mockApp(page, app, WASM);
  await page.setViewportSize({ width: 960, height: 540 });
  await openBlueprint(page, instId);

  await page.waitForFunction(() => {
    const s = (window as any).caliperBlueprint?.debugState();
    const sc = s?.uiPieces?.scrubber?.stats;
    const mi = s?.uiPieces?.mirror?.stats;
    const prog = s?.programs?.view?.programs?.[0];
    return Boolean(sc) && sc.state === 'ready' && !sc.errorCard && sc.frames >= 2 &&
      Boolean(mi) && mi.state === 'ready' && !mi.errorCard && mi.frames >= 2 &&
      Boolean(prog) && prog.module === 'running' && prog.frames >= 2;
  }, null, { timeout: 60_000, polling: 100 });

  // Initial live state (step 30): left half blue (0, 0, 255), right half (30/40, 30/40, live=1).
  const initialUi = await page.evaluate(() => (window as any).caliperBlueprint.debugState().uiPieces.scrubber.stats);
  expect(initialUi.cursorState).toMatchObject({ step: 30, first: 10, latest: 30, live: true, has_history: true, steps: [10, 20, 30] });
  const left30 = await sampleSceneRgb(page, 'view', 0.25, 0.5);
  const right30 = await sampleSceneRgb(page, 'view', 0.75, 0.5);
  expect(left30[0]).toBeLessThan(15);
  expect(left30[1]).toBeLessThan(15);
  expect(left30[2]).toBeGreaterThan(235);
  expect(right30[0]).toBeGreaterThan(175);
  expect(right30[1]).toBeGreaterThan(175);
  expect(right30[2]).toBeGreaterThan(235);

  // 1. Click "Step 10" -> cursor.set(10): scene switches to red (step 10) and sibling mirror updates to step 10.
  await clickUiWidget(page, 'scrubber', 'Step 10');
  await page.waitForFunction(() => {
    const s = (window as any).caliperBlueprint?.debugState();
    return s?.uiPieces?.scrubber?.stats?.cursorState?.step === 10 &&
      s?.uiPieces?.scrubber?.stats?.cursorState?.live === false &&
      s?.uiPieces?.mirror?.stats?.cursorState?.step === 10 &&
      s?.uiPieces?.mirror?.stats?.cursorState?.live === false &&
      s?.programs?.view?.programs?.[0]?.step === 10;
  }, null, { timeout: 10_000, polling: 50 });

  const left10 = await sampleSceneRgb(page, 'view', 0.25, 0.5);
  const right10 = await sampleSceneRgb(page, 'view', 0.75, 0.5);
  expect(left10[0]).toBeGreaterThan(235);
  expect(left10[1]).toBeLessThan(15);
  expect(left10[2]).toBeLessThan(15);
  expect(Math.abs(right10[0] - 64)).toBeLessThan(15);
  expect(Math.abs(right10[1] - 64)).toBeLessThan(15);
  expect(right10[2]).toBeLessThan(15);

  // 2. Click "Step +1" -> cursor.step(1): advances to step 20 (green) on the next frame.
  await clickUiWidget(page, 'scrubber', 'Step +1');
  await page.waitForFunction(() => {
    const s = (window as any).caliperBlueprint?.debugState();
    return s?.uiPieces?.scrubber?.stats?.cursorState?.step === 20 &&
      s?.uiPieces?.mirror?.stats?.cursorState?.step === 20 &&
      s?.programs?.view?.programs?.[0]?.step === 20;
  }, null, { timeout: 10_000, polling: 50 });

  const left20 = await sampleSceneRgb(page, 'view', 0.25, 0.5);
  const right20 = await sampleSceneRgb(page, 'view', 0.75, 0.5);
  expect(left20[0]).toBeLessThan(15);
  expect(left20[1]).toBeGreaterThan(235);
  expect(left20[2]).toBeLessThan(15);
  expect(Math.abs(right20[0] - 128)).toBeLessThan(15);
  expect(Math.abs(right20[1] - 128)).toBeLessThan(15);
  expect(right20[2]).toBeLessThan(15);

  // 3. Click "Follow Live" -> cursor.follow(): returns to live step 30 (blue, live=1).
  await clickUiWidget(page, 'scrubber', 'Follow Live');
  await page.waitForFunction(() => {
    const s = (window as any).caliperBlueprint?.debugState();
    return s?.uiPieces?.scrubber?.stats?.cursorState?.step === 30 &&
      s?.uiPieces?.scrubber?.stats?.cursorState?.live === true &&
      s?.uiPieces?.mirror?.stats?.cursorState?.step === 30 &&
      s?.uiPieces?.mirror?.stats?.cursorState?.live === true &&
      s?.programs?.view?.programs?.[0]?.step === 30;
  }, null, { timeout: 10_000, polling: 50 });

  const leftFollow = await sampleSceneRgb(page, 'view', 0.25, 0.5);
  const rightFollow = await sampleSceneRgb(page, 'view', 0.75, 0.5);
  expect(leftFollow[0]).toBeLessThan(15);
  expect(leftFollow[1]).toBeLessThan(15);
  expect(leftFollow[2]).toBeGreaterThan(235);
  expect(rightFollow[0]).toBeGreaterThan(175);
  expect(rightFollow[1]).toBeGreaterThan(175);
  expect(rightFollow[2]).toBeGreaterThan(235);

  // Zero HTTP write commands sent to server (only viewer reads and WASM asset fetches).
  expect(app.requests.every((r) =>
    r.name === 'blueprint.get' || r.name === 'panel.data' || r.name.startsWith('GET caliper-views'),
  ), `unexpected requests: ${JSON.stringify(app.requests.map((r) => r.name))}`).toBe(true);
  expect(pageErrors).toEqual([]);
});

test('page-local cursor.set({ playing = true }), live resume after cursor.follow(), and run restart update UI and WGSL { state: cursor }', async ({ page }) => {
  test.setTimeout(120_000);
  const pageErrors: string[] = [];
  page.on('pageerror', (e) => pageErrors.push(e.message));

  const cursorBoundManifest = {
    draw: {
      camera: 'pan_zoom',
      passes: [
        {
          blend: 'opaque',
          depth: 'none',
          fragment: 'quad_fs',
          kind: 'render',
          vertex: 'quad_vs',
          vertices: 6,
        },
      ],
    },
    name: 'cursor_param_probe',
    params: [
      { max: 100, min: 0, name: 'cursor_step' },
      { max: 1, min: 0, name: 'cursor_live', type: 'u32' },
    ],
    resources: [
      { count: 1, element: 'vec4<f32>', id: 'swatch', keep: 16, kind: 'buffer' },
    ],
    version: 1,
  };

  const cursorBoundDrawWgsl = `struct QuadOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn quad_vs(@builtin(vertex_index) v: u32) -> QuadOut {
    var pos = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0),
    );
    var uvs = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 1.0),
    );
    var out: QuadOut;
    out.position = vec4<f32>(pos[min(v, 5u)], 0.0, 1.0);
    out.uv = uvs[min(v, 5u)];
    return out;
}

@fragment
fn quad_fs(in: QuadOut) -> @location(0) vec4<f32> {
    if (in.uv.x < 0.5) {
        return vec4<f32>(clamp(swatch[0].rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }
    let p_step = clamp(params.cursor_step / 40.0, 0.0, 1.0);
    let v_step = clamp(f32(caliper_view.step.x) / 40.0, 0.0, 1.0);
    let p_live = select(0.0, 1.0, params.cursor_live != 0u);
    return vec4<f32>(p_step, v_step, p_live, 1.0);
}
`;

  const drawHash = channelPieceHash(cursorBoundManifest, cursorBoundDrawWgsl);
  const scrubUiScript = `--!strict
local function draw(_ctx: UiContext): ()
    local cur = cursor.get()
    ui.text_mono(string.format("step=%d live=%s play=%s", cur.step, tostring(cur.live), tostring(cur.playing)))
    if ui.button("Play", 120, 26) then
        cursor.set({ playing = true })
    end
    if ui.button("Step 10", 120, 26) then
        cursor.set(10)
    end
    if ui.button("Follow Live", 120, 26) then
        cursor.follow()
    end
end
return { draw = draw }
`;

  const mirrorUiScript = `--!strict
local function draw(_ctx: UiContext): ()
    local cur = cursor.get()
    local raw_pstep = params.get("p_step")
    local pstep = if type(raw_pstep) == "number" then raw_pstep else -1
    if math.abs(pstep - cur.step) > 0.5 then
        error(string.format("mirror param p_step=%.1f diverged from cur.step=%d", pstep, cur.step))
    end
    ui.text_mono(string.format("mirror step=%d p=%.0f live=%s play=%s", cur.step, pstep, tostring(cur.live), tostring(cur.playing)))
end
return { draw = draw }
`;

  const instId = 'channel_cursor_live_resume';
  const cursorInfoV1 = {
    step: 30,
    first: 10,
    latest: 30,
    live: true,
    playing: false,
    speed: 10,
    has_history: true,
    steps: [10, 20, 30],
  };

  const blueprint: Json = {
    caliper_blueprint: 4,
    instrument: { title: 'Live Resume and Playback' },
    panel: [
      { id: 'scrubber', primitive: 'ui', title: 'Scrubber' },
      { id: 'mirror', primitive: 'ui', title: 'Mirror' },
      { id: 'view', primitive: 'scene', title: 'Scene' },
    ],
    program: [
      {
        id: 'scrub_prog',
        panel: 'scrubber',
        piece: { name: 'cursor_play_scrub', version: 1, from: 'inline', hash: 'sha256:' + 'd'.repeat(64) },
      },
      {
        id: 'mirror_prog',
        panel: 'mirror',
        piece: { name: 'cursor_param_mirror', version: 1, from: 'inline', hash: 'sha256:' + 'e'.repeat(64) },
        params: { p_step: { state: 'cursor' } },
      },
      {
        id: 'probe',
        panel: 'view',
        piece: { name: 'cursor_param_probe', version: 1, from: 'inline', hash: drawHash },
        params: {
          cursor_step: { state: 'cursor' },
          cursor_live: { state: 'cursor', field: 'live' },
        },
      },
    ],
    layout: {
      split: 'horizontal',
      ratio: 0.45,
      children: [
        { split: 'vertical', ratio: 0.65, children: ['scrubber', 'mirror'] },
        'view',
      ],
    },
  };

  const makePanels = (ci: Json, resources: Json[], ver: string) => ({
    scrubber: ready('scrubber', 'ui', {
      series: {},
      tensors: {},
      tables: {},
      states: {},
      step: ci.step,
      cursor_info: ci,
      ui_piece: {
        id: 'scrub_prog',
        title: 'Scrubber',
        piece: { name: 'cursor_play_scrub', version: 1, from: 'inline', hash: 'sha256:' + 'd'.repeat(64) },
        state: 'ready',
        error: null,
        frame_ms: 16.0,
        params: {},
        source: scrubUiScript,
        resources: {},
        selections: {},
      },
    }, ver),
    mirror: ready('mirror', 'ui', {
      series: {},
      tensors: {},
      tables: {},
      states: {},
      step: ci.step,
      cursor_info: ci,
      ui_piece: {
        id: 'mirror_prog',
        title: 'Mirror',
        piece: { name: 'cursor_param_mirror', version: 1, from: 'inline', hash: 'sha256:' + 'e'.repeat(64) },
        state: 'ready',
        error: null,
        frame_ms: 16.0,
        params: { p_step: ci.step },
        source: mirrorUiScript,
        resources: {},
        selections: {},
      },
    }, ver),
    view: ready('view', 'scene', {
      scene: null,
      cursor_info: ci,
      programs: [
        {
          id: 'probe',
          title: 'Cursor Param Probe',
          piece: { name: 'cursor_param_probe', version: 1, from: 'inline' },
          state: 'ready',
          error: null,
          params: { cursor_step: ci.step, cursor_live: ci.live ? 1 : 0 },
          instance: {
            op: 'set',
            id: 'probe',
            piece: { name: 'cursor_param_probe', version: 1, hash: drawHash, from: 'inline' },
            manifest: cursorBoundManifest,
            bind: {},
            params: { cursor_step: ci.step, cursor_live: ci.live ? 1 : 0 },
            panel: 'view',
            segments: [],
            common: '',
            draw: cursorBoundDrawWgsl,
          },
          resources,
        },
      ],
    }, ver),
  });

  const resourcesV1 = [
    swatchResource(10, [1.0, 0.0, 0.0, 1.0], 'v10'),
    swatchResource(20, [0.0, 1.0, 0.0, 1.0], 'v20'),
    swatchResource(30, [0.0, 0.0, 1.0, 1.0], 'v30'),
  ];
  const app: MockApp = {
    blueprints: { [instId]: blueprint },
    data: { [instId]: makePanels(cursorInfoV1, resourcesV1, 'v1') },
    requests: [],
  };
  await mockApp(page, app, WASM);
  await page.setViewportSize({ width: 960, height: 540 });
  await openBlueprint(page, instId);

  await page.waitForFunction(() => {
    const s = (window as any).caliperBlueprint?.debugState();
    const sc = s?.uiPieces?.scrubber?.stats;
    const mi = s?.uiPieces?.mirror?.stats;
    const prog = s?.programs?.view?.programs?.[0];
    return Boolean(sc) && sc.state === 'ready' && !sc.errorCard && sc.frames >= 2 &&
      Boolean(mi) && mi.state === 'ready' && !mi.errorCard && mi.frames >= 2 &&
      Boolean(prog) && prog.module === 'running' && prog.frames >= 2;
  }, null, { timeout: 60_000, polling: 100 });

  // 1. Click "Play" -> cursor.set({ playing = true }) detaches live and preserves playing = true across frames.
  await clickUiWidget(page, 'scrubber', 'Play');
  await page.waitForFunction(() => {
    const s = (window as any).caliperBlueprint?.debugState();
    return s?.uiPieces?.scrubber?.stats?.cursorState?.live === false &&
      s?.uiPieces?.scrubber?.stats?.cursorState?.playing === true &&
      s?.uiPieces?.mirror?.stats?.cursorState?.live === false &&
      s?.uiPieces?.mirror?.stats?.cursorState?.playing === true &&
      !s?.uiPieces?.mirror?.stats?.errorCard &&
      s?.localCursor?.live === false &&
      s?.localCursor?.playing === true;
  }, null, { timeout: 10_000, polling: 50 });

  // Wait two extra animation frames to confirm decode_cursor_object does not wipe playing back to false.
  const rightPlay = await sampleSceneRgb(page, 'view', 0.75, 0.5);
  expect(rightPlay[2]).toBeLessThan(15); // params.cursor_live == 0
  const afterPlayFrames = await page.evaluate(() => (window as any).caliperBlueprint.debugState());
  expect(afterPlayFrames.uiPieces.scrubber.stats.cursorState).toMatchObject({ step: 30, live: false, playing: true });
  expect(afterPlayFrames.uiPieces.mirror.stats.cursorState).toMatchObject({ step: 30, live: false, playing: true });

  // 2. Scrub to Step 10, then click Follow Live (returns to live at step 30).
  await clickUiWidget(page, 'scrubber', 'Step 10');
  await page.waitForFunction(() => {
    const s = (window as any).caliperBlueprint?.debugState();
    return s?.uiPieces?.scrubber?.stats?.cursorState?.step === 10 &&
      s?.uiPieces?.scrubber?.stats?.cursorState?.live === false &&
      s?.uiPieces?.scrubber?.stats?.cursorState?.playing === false &&
      s?.programs?.view?.programs?.[0]?.step === 10;
  }, null, { timeout: 10_000, polling: 50 });

  // Eviction advances the floor of the same run while this page holds step 10.
  const beforeEviction = app.requests.length;
  const afterEviction = { ...cursorInfoV1, first: 20, steps: [20, 30] };
  app.data[instId] = makePanels(afterEviction, resourcesV1.slice(1), 'v1-evicted');
  await page.evaluate(() => (window as any).caliperBlueprint.refresh());
  await page.waitForFunction(() => {
    const s = (window as any).caliperBlueprint?.debugState();
    return s?.localCursor?.step === 20 && s.localCursor.live === false && s.localCursor.playing === false &&
      s?.uiPieces?.scrubber?.stats?.cursorState?.step === 20 &&
      s?.uiPieces?.mirror?.stats?.cursorState?.step === 20 &&
      s?.programs?.view?.programs?.[0]?.step === 20;
  }, null, { timeout: 10_000, polling: 50 });
  expect(app.requests.slice(beforeEviction).some(
    (request) => request.name === 'panel.data' && request.args.cursor_step === 20,
  )).toBe(true);

  await clickUiWidget(page, 'scrubber', 'Follow Live');
  await page.waitForFunction(() => {
    const s = (window as any).caliperBlueprint?.debugState();
    return s?.uiPieces?.scrubber?.stats?.cursorState?.step === 30 &&
      s?.uiPieces?.scrubber?.stats?.cursorState?.live === true &&
      s?.programs?.view?.programs?.[0]?.step === 30;
  }, null, { timeout: 10_000, polling: 50 });

  // 3. New live step 40 arrives after cursor.follow(): UI, debugState().localCursor, WGSL { state: 'cursor' },
  //    and WebPrograms resource draws must all advance to step 40 (yellow swatch, right half RGB = 255, 255, 255).
  const cursorInfoV2 = {
    step: 40,
    first: 10,
    latest: 40,
    live: true,
    playing: false,
    speed: 10,
    has_history: true,
    steps: [10, 20, 30, 40],
  };
  const resourcesV2 = [...resourcesV1, swatchResource(40, [1.0, 1.0, 0.0, 1.0], 'v40')];
  app.data[instId] = makePanels(cursorInfoV2, resourcesV2, 'v2');
  await page.evaluate(() => (window as any).caliperBlueprint.refresh());

  await page.waitForFunction(() => {
    const s = (window as any).caliperBlueprint?.debugState();
    return s?.uiPieces?.scrubber?.stats?.cursorState?.step === 40 &&
      s?.uiPieces?.scrubber?.stats?.cursorState?.live === true &&
      s?.uiPieces?.mirror?.stats?.cursorState?.step === 40 &&
      !s?.uiPieces?.mirror?.stats?.errorCard &&
      s?.localCursor?.step === 40 &&
      s?.localCursor?.live === true &&
      s?.programs?.view?.programs?.[0]?.step === 40;
  }, null, { timeout: 10_000, polling: 50 });

  const left40 = await sampleSceneRgb(page, 'view', 0.25, 0.5);
  const right40 = await sampleSceneRgb(page, 'view', 0.75, 0.5);
  expect(left40[0]).toBeGreaterThan(235);
  expect(left40[1]).toBeGreaterThan(235);
  expect(left40[2]).toBeLessThan(15);
  expect(right40[0]).toBeGreaterThan(235); // params.cursor_step == 40
  expect(right40[1]).toBeGreaterThan(235); // caliper_view.step.x == 40
  expect(right40[2]).toBeGreaterThan(235); // params.cursor_live == 1

  // 4. Run restart: latest drops from 40 back to 0 (cyan swatch). localCursor and resource ring reset cleanly.
  const cursorInfoV3 = {
    step: 0,
    first: 0,
    latest: 0,
    live: true,
    playing: false,
    speed: 10,
    has_history: true,
    steps: [0],
  };
  app.data[instId] = makePanels(cursorInfoV3, [swatchResource(0, [0.0, 1.0, 1.0, 1.0], 'v0_restart')], 'v3');
  await page.evaluate(() => (window as any).caliperBlueprint.refresh());

  await page.waitForFunction(() => {
    const s = (window as any).caliperBlueprint?.debugState();
    return s?.localCursor === null &&
      s?.uiPieces?.scrubber?.stats?.cursorState?.step === 0 &&
      s?.uiPieces?.scrubber?.stats?.cursorState?.live === true &&
      s?.programs?.view?.programs?.[0]?.step === 0;
  }, null, { timeout: 10_000, polling: 50 });

  const leftRestart = await sampleSceneRgb(page, 'view', 0.25, 0.5);
  const rightRestart = await sampleSceneRgb(page, 'view', 0.75, 0.5);
  expect(leftRestart[0]).toBeLessThan(15);
  expect(leftRestart[1]).toBeGreaterThan(235);
  expect(leftRestart[2]).toBeGreaterThan(235);
  expect(rightRestart[0]).toBeLessThan(15);
  expect(rightRestart[1]).toBeLessThan(15);
  expect(rightRestart[2]).toBeGreaterThan(235);

  expect(app.requests.every((r) =>
    r.name === 'blueprint.get' || r.name === 'panel.data' || r.name.startsWith('GET caliper-views'),
  ), `unexpected requests: ${JSON.stringify(app.requests.map((r) => r.name))}`).toBe(true);
  expect(pageErrors).toEqual([]);
});

// ---- Embedded GPU scene views inside UI panels (scene.* and [draw] programs on ui panels) ----

async function sampleUiSceneRgb(
  page: Page,
  panel: string,
  sceneId: string,
  fracX: number,
  fracY: number,
): Promise<[number, number, number]> {
  return page.evaluate(([panelId, sid, fx, fy]) => new Promise<[number, number, number]>((done, fail) => {
    const bp = (window as any).caliperBlueprint;
    const canvas = bp.uiPieces.canvasOf(panelId) as HTMLCanvasElement | null;
    const stats = bp.debugState().uiPieces?.[panelId]?.stats;
    const widget = stats?.widgets?.find((w: any) => w.kind === 'scene' && w.label === sid);
    if (!canvas || !widget) {
      fail(new Error(`missing UI canvas or scene widget "${sid}" in panel "${panelId}"`));
      return;
    }
    const raf = window.requestAnimationFrame.bind(window);
    raf(() => raf(() => {
      const r = canvas.getBoundingClientRect();
      const probe = document.createElement('canvas');
      probe.width = canvas.width;
      probe.height = canvas.height;
      const g = probe.getContext('2d', { willReadFrequently: true })!;
      g.drawImage(canvas, 0, 0);
      const scaleX = canvas.width / Math.max(1, r.width);
      const scaleY = canvas.height / Math.max(1, r.height);
      const cx = (widget.rect[0] + widget.rect[2] * fx) * scaleX;
      const cy = (widget.rect[1] + widget.rect[3] * fy) * scaleY;
      const px = Math.max(0, Math.min(canvas.width - 1, Math.floor(cx)));
      const py = Math.max(0, Math.min(canvas.height - 1, Math.floor(cy)));
      const d = g.getImageData(px, py, 1, 1).data;
      done([d[0], d[1], d[2]]);
    }));
  }), [panel, sceneId, fracX, fracY] as [string, string, number, number]);
}

async function clickUiSceneFrac(
  page: Page,
  panel: string,
  sceneId: string,
  fracX: number,
  fracY: number,
): Promise<void> {
  const target = await page.evaluate(([panelId, sid, fx, fy]) => {
    const bp = (window as any).caliperBlueprint;
    const stats = bp.debugState().uiPieces?.[panelId]?.stats;
    const w = stats?.widgets?.find((item: any) => item.kind === 'scene' && item.label === sid);
    const canvas = bp.uiPieces.canvasOf(panelId) as HTMLCanvasElement | null;
    if (!w || !canvas) return null;
    const r = canvas.getBoundingClientRect();
    return {
      x: r.left + w.rect[0] + w.rect[2] * fx,
      y: r.top + w.rect[1] + w.rect[3] * fy,
    };
  }, [panel, sceneId, fracX, fracY] as [string, string, number, number]);
  expect(target, `scene widget "${sceneId}" in UI panel "${panel}"`).not.toBeNull();
  await page.mouse.click(target!.x, target!.y, { delay: 40 });
  await page.mouse.move(1, 1);
}

test('embedded scene.points, scene.lines, scene.draw_* overlay, and GPU click inp.pick work inside a UI panel', async ({ page }) => {
  test.setTimeout(120_000);
  // Keep GPU readback pending across frames, as on a busy software adapter.
  await page.addInitScript(() => {
    const buffer = (globalThis as any).GPUBuffer;
    if (!buffer) return;
    const mapAsync = buffer.prototype.mapAsync;
    buffer.prototype.mapAsync = async function (...args: unknown[]) {
      await mapAsync.apply(this, args);
      for (let frame = 0; frame < 3; ++frame)
        await new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));
    };
  });
  const pageErrors: string[] = [];
  page.on('pageerror', (e) => pageErrors.push(e.message));

  const uiScript = `--!strict
local function draw(_ctx: UiContext): ()
    local raw_idx = state.get("picked_idx")
    local idx = if type(raw_idx) == "number" then raw_idx else -1
    local raw_ent = state.get("picked_ent")
    local ent = if type(raw_ent) == "string" then raw_ent else ""
    ui.text_mono(string.format("pick=%s:%d", ent, idx))
    if scene.begin("tour", 320, 240, { interactive = false, half_height = 1.0 }) then
        scene.points("pts", {
            xs = { 0.0 },
            ys = { 0.0 },
            colors = { theme.rgba(255, 40, 40, 255) },
            size = 24,
        })
        scene.lines("seg", {
            xs = { 0.4, 0.9 },
            ys = { 0.0, 0.0 },
            color = theme.rgba(40, 230, 70, 255),
            width = 10,
        })
        local ox, oy = scene.world_to_pixels(-0.5, 0.0)
        if math.abs(ox - 100.0) > 1.5 or math.abs(oy - 120.0) > 1.5 then
            error(string.format("expected viewport-local world_to_pixels (~100, 120), got (%.2f, %.2f)", ox, oy))
        end
        scene.draw_circle_filled(ox, oy, 14, theme.rgba(40, 120, 255, 255))
        scene.draw_rect(12, 12, 80, 40, theme.rgba(255, 220, 30, 255), 3)
        local inp = scene.finish()
        if inp.pick then
            state.set("picked_idx", inp.pick.index or -1)
            state.set("picked_ent", inp.pick.entity or "")
        end
    end
end
return { draw = draw }
`;

  const instId = 'ui_embedded_scene_pick';
  const blueprint: Json = {
    caliper_blueprint: 4,
    instrument: { title: 'UI Embedded Scene Pick' },
    state: [
      { id: 'picked_idx', type: 'integer', default: -1 },
      { id: 'picked_ent', type: 'text', default: '' },
    ],
    panel: [
      { id: 'viewer', primitive: 'ui', title: 'Embedded Scene' },
    ],
    program: [
      {
        id: 'viewer_ui',
        panel: 'viewer',
        piece: { name: 'scene_tour_ui', version: 1, from: 'inline', hash: 'sha256:' + 'f'.repeat(64) },
      },
    ],
    layout: 'viewer',
  };

  const viewerData = ready('viewer', 'ui', {
    series: {},
    tensors: {},
    tables: {},
    states: { picked_idx: -1, picked_ent: '' },
    step: 0,
    ui_piece: {
      id: 'viewer_ui',
      title: 'Embedded Scene',
      piece: { name: 'scene_tour_ui', version: 1, from: 'inline', hash: 'sha256:' + 'f'.repeat(64) },
      state: 'ready',
      error: null,
      frame_ms: 16.0,
      params: {},
      source: uiScript,
      resources: {},
      selections: {},
    },
  });

  const app: MockApp = {
    blueprints: { [instId]: blueprint },
    data: { [instId]: { viewer: viewerData } },
    requests: [],
  };
  await mockApp(page, app, WASM);
  await page.setViewportSize({ width: 640, height: 480 });
  await openBlueprint(page, instId);

  await page.waitForFunction(() => {
    const s = (window as any).caliperBlueprint?.debugState();
    const ui = s?.uiPieces?.viewer?.stats;
    return Boolean(ui) && ui.state === 'ready' && !ui.errorCard && ui.frames >= 2 &&
      ui.sceneViewsDrawn === 1 &&
      Array.isArray(ui.widgets) && ui.widgets.some((w: any) => w.kind === 'scene' && w.label === 'tour');
  }, null, { timeout: 60_000, polling: 100 });

  // 1. Center (world 0, 0): red GPU points@1 disc.
  await expect.poll(async () => {
    const [r, g, b] = await sampleUiSceneRgb(page, 'viewer', 'tour', 0.5, 0.5);
    return r > 180 && g < 90 && b < 90;
  }, { timeout: 15_000, message: 'red GPU points@1 disc at viewport center' }).toBe(true);

  // 2. Right side (world 0.65, 0 -> fracX = (0.65 / (4/3) + 1) / 2 = 0.74375): green GPU lines@1 segment.
  await expect.poll(async () => {
    const [r, g, b] = await sampleUiSceneRgb(page, 'viewer', 'tour', 0.74375, 0.5);
    return g > 160 && r < 100 && b < 110;
  }, { timeout: 10_000, message: 'green GPU lines@1 segment at world (0.65, 0)' }).toBe(true);

  // 3. Left side (world -0.5, 0 -> fracX = (-0.5 / (4/3) + 1) / 2 = 0.3125): blue scene.draw_circle_filled overlay.
  await expect.poll(async () => {
    const [r, g, b] = await sampleUiSceneRgb(page, 'viewer', 'tour', 0.3125, 0.5);
    return b > 180 && r < 90 && g > 70 && g < 170;
  }, { timeout: 10_000, message: 'blue scene.draw_circle_filled overlay at world (-0.5, 0)' }).toBe(true);

  // 3b. Top-left viewport-local border (x=52/320=0.1625, y=12/240=0.05): yellow scene.draw_rect border pixels.
  await expect.poll(async () => {
    const [r, g, b] = await sampleUiSceneRgb(page, 'viewer', 'tour', 52 / 320, 12 / 240);
    return r > 200 && g > 170 && b < 80;
  }, { timeout: 10_000, message: 'yellow scene.draw_rect border pixels at viewport-local (52, 12)' }).toBe(true);

  // 4. Click viewport center -> WebGPU FramePick resolves inp.pick (index == 0, entity == "pts").
  await clickUiSceneFrac(page, 'viewer', 'tour', 0.5, 0.5);
  await page.waitForFunction(() => {
    const s = (window as any).caliperBlueprint?.debugState();
    const sv = s?.uiPieces?.viewer?.stats?.stateValues;
    return sv?.picked_idx === 0 && sv?.picked_ent === 'pts' &&
      s?.localState?.picked_idx === 0 && s?.localState?.picked_ent === 'pts';
  }, null, { timeout: 15_000, polling: 50 });

  const finalUi = await page.evaluate(() => (window as any).caliperBlueprint.debugState().uiPieces.viewer.stats);
  expect(finalUi.errorCard).toBe(false);
  expect(finalUi.commandsQueued).toBe(0);
  expect(app.requests.every((r) =>
    r.name === 'blueprint.get' || r.name === 'panel.data' || r.name.startsWith('GET caliper-views'),
  ), `unexpected requests: ${JSON.stringify(app.requests.map((r) => r.name))}`).toBe(true);
  expect(pageErrors).toEqual([]);
});

test('embedded [draw] program targeting a UI panel responds immediately to local state.set and cursor.set', async ({ page }) => {
  test.setTimeout(120_000);
  const pageErrors: string[] = [];
  page.on('pageerror', (e) => pageErrors.push(e.message));

  // The installed Stable Diffusion demo retains 51 PNDM evaluations.
  const retainedSteps = Array.from({ length: 51 }, (_, i) => i + 1);
  const drawManifest = { ...CHANNEL_PROBE_MANIFEST,
    resources: CHANNEL_PROBE_MANIFEST.resources.map((resource) =>
      ({ ...resource, keep: retainedSteps.length })),
  };
  const drawHash = channelPieceHash(drawManifest, CHANNEL_PROBE_DRAW_WGSL);
  const uiScript = `--!strict
local function draw(_ctx: UiContext): ()
    local raw_gain = state.get("gain")
    local g: number = if type(raw_gain) == "number" then raw_gain else 0.5
    local cur = cursor.get()
    ui.text_mono(string.format("gain=%.2f step=%d", g, cur.step))
    if ui.button("Max Gain", 120, 26) then
        state.set("gain", 1.0)
    end
    ui.same_line()
    if ui.button("Step 10", 120, 26) then
        cursor.set(10)
    end
    if scene.begin("shader_vp", 320, 200, { interactive = false, program = "probe" }) then
        scene.finish()
    end
end
return { draw = draw }
`;

  const instId = 'ui_embedded_draw_program';
  const cursorInfo = {
    step: 20,
    first: 1,
    latest: 51,
    live: false,
    playing: false,
    speed: 10,
    has_history: true,
    steps: retainedSteps,
  };
  const blueprint: Json = {
    caliper_blueprint: 4,
    instrument: { title: 'UI Embedded Draw Program' },
    state: [
      { id: 'gain', type: 'number', default: 0.5, min: 0.0, max: 1.0 },
    ],
    panel: [
      { id: 'combo', primitive: 'ui', title: 'Combo Panel' },
    ],
    program: [
      {
        id: 'combo_ui',
        panel: 'combo',
        piece: { name: 'combo_ui_piece', version: 1, from: 'inline', hash: 'sha256:' + '1'.repeat(64) },
      },
      {
        id: 'probe',
        panel: 'combo',
        piece: { name: 'channel_probe', version: 1, from: 'inline', hash: drawHash },
        params: {
          gain: { state: 'gain', default: 0.5 },
          invert: 0,
        },
      },
    ],
    layout: 'combo',
  };

  // Step 10 = green swatch, step 20 = red swatch.
  const comboData = ready('combo', 'ui', {
    series: {},
    tensors: {},
    tables: {},
    states: { gain: 0.5 },
    step: 20,
    cursor_info: cursorInfo,
    ui_piece: {
      id: 'combo_ui',
      title: 'Combo Panel',
      piece: { name: 'combo_ui_piece', version: 1, from: 'inline', hash: 'sha256:' + '1'.repeat(64) },
      state: 'ready',
      error: null,
      frame_ms: 16.0,
      params: {},
      source: uiScript,
      resources: {},
      selections: {},
    },
    programs: [
      {
        id: 'probe',
        title: 'Channel Probe',
        piece: { name: 'channel_probe', version: 1, from: 'inline' },
        state: 'ready',
        error: null,
        params: { gain: 0.5, invert: 0 },
        instance: {
          op: 'set',
          id: 'probe',
          piece: { name: 'channel_probe', version: 1, hash: drawHash, from: 'inline' },
          manifest: drawManifest,
          bind: {},
          params: { gain: 0.5, invert: 0 },
          panel: 'combo',
          segments: [],
          common: '',
          draw: CHANNEL_PROBE_DRAW_WGSL,
        },
        resources: retainedSteps.map((step) => swatchResource(step,
          step === 10 ? [0.0, 1.0, 0.0, 1.0] : [1.0, 0.0, 0.0, 1.0], `v${step}`)),
      },
    ],
  });

  const app: MockApp = {
    blueprints: { [instId]: blueprint },
    data: { [instId]: { combo: comboData } },
    requests: [],
  };
  await mockApp(page, app, WASM);
  await page.setViewportSize({ width: 640, height: 480 });
  await openBlueprint(page, instId);

  await page.waitForFunction(() => {
    const s = (window as any).caliperBlueprint?.debugState();
    const ui = s?.uiPieces?.combo?.stats;
    const prog = s?.uiPieces?.combo?.programs?.[0];
    return Boolean(ui) && ui.state === 'ready' && !ui.errorCard && ui.frames >= 2 &&
      ui.sceneViewsDrawn === 1 &&
      Boolean(prog) && prog.module === 'running' && prog.frames >= 2;
  }, null, { timeout: 60_000, polling: 100 });

  // Initial: step 20 red * 0.5 => (~128, 0, 0) on the left half of shader_vp.
  await expect.poll(async () => {
    const [r, g, b] = await sampleUiSceneRgb(page, 'combo', 'shader_vp', 0.25, 0.5);
    return r > 100 && r < 160 && g < 15 && b < 15;
  }, { timeout: 10_000, message: 'initial embedded shader renders red * 0.5' }).toBe(true);

  // 1. Click "Max Gain" -> state.set("gain", 1.0) updates embedded WebGPU shader pixels to full red (~255, 0, 0).
  await clickUiWidget(page, 'combo', 'Max Gain');
  await page.waitForFunction(() => {
    const s = (window as any).caliperBlueprint?.debugState();
    return s?.localState?.gain === 1 && s?.uiPieces?.combo?.programs?.[0]?.params?.gain === 1;
  }, null, { timeout: 10_000, polling: 50 });

  await expect.poll(async () => {
    const [r, g, b] = await sampleUiSceneRgb(page, 'combo', 'shader_vp', 0.25, 0.5);
    return r > 235 && g < 15 && b < 15;
  }, { timeout: 10_000, message: 'state.set(gain, 1.0) updates embedded shader pixels to full red' }).toBe(true);

  // 2. Click "Step 10" -> same-WASM-instance cursor.set(10) scrubs embedded shader immediately to green (~0, 255, 0).
  await clickUiWidget(page, 'combo', 'Step 10');
  await page.waitForFunction(() => {
    const s = (window as any).caliperBlueprint?.debugState();
    const ui = s?.uiPieces?.combo?.stats;
    return ui?.state === 'ready' && ui?.shownStep === 10 &&
      ui?.cursorState?.step === 10 && ui?.cursorState?.live === false &&
      s?.uiPieces?.combo?.programs?.[0]?.step === 10;
  }, null, { timeout: 10_000, polling: 50 });

  await expect.poll(async () => {
    const [r, g, b] = await sampleUiSceneRgb(page, 'combo', 'shader_vp', 0.25, 0.5);
    return r < 15 && g > 235 && b < 15;
  }, { timeout: 10_000, message: 'cursor.set(10) scrubs embedded shader pixels to green' }).toBe(true);

  const scrubFrames = await page.evaluate(async (steps) => {
    const mounts = (window as any).caliperBlueprint.uiPieces.mounts;
    const handle = mounts.get('combo').handle;
    const frames = [];
    for (const step of [...steps, ...steps.slice(0, -1).reverse()]) {
      handle.feedUiData({ series: {}, tensors: {}, tables: {}, resources: {}, selections: {}, step,
        cursor: { step, first: 1, latest: steps.length, live: false, playing: false, speed: 10,
          has_history: true, steps } });
      handle.setCursor(step, false);
      await new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));
      const ui = typeof handle.stats.ui === 'string' ? JSON.parse(handle.stats.ui) : handle.stats.ui;
      const programs = typeof handle.stats.programs === 'string'
        ? JSON.parse(handle.stats.programs) : handle.stats.programs;
      frames.push({ requested: step, state: ui.state, shown: ui.shownStep,
        partial: ui.partialFrame, held: ui.keptLastGoodFrame, resource: programs[0].step });
    }
    return frames;
  }, retainedSteps);
  for (const frame of scrubFrames) {
    expect(frame).toEqual({ requested: frame.requested, state: 'ready', shown: frame.requested,
      partial: false, held: false, resource: frame.requested });
  }

  const finalUi = await page.evaluate(() => (window as any).caliperBlueprint.debugState().uiPieces.combo.stats);
  expect(finalUi.errorCard).toBe(false);
  expect(finalUi.commandsQueued).toBe(0);
  expect(app.requests.every((r) =>
    r.name === 'blueprint.get' || r.name === 'panel.data' || r.name.startsWith('GET caliper-views'),
  ), `unexpected requests: ${JSON.stringify(app.requests.map((r) => r.name))}`).toBe(true);
  expect(pageErrors).toEqual([]);
});
