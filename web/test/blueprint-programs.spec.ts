// The Caliper Web page draws the recorded MNIST scenes and scripted UI from page.snapshot.
// Mouse input, cursor holds and state writes stay in the browser's shared runtime.
import { test, expect, type JSHandle, type Page } from '@playwright/test';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { mockApp, openBlueprint, panelData, snapshot, tensorSlot, VIEWS_FILES, WASM, type Json, type MockApp } from './blueprint-mock.js';
import { attachUiPiece } from './ui-snapshot.js';
import { REPO } from './util.js';

const FIXTURE = path.join(REPO, 'tests', 'draw_parity', 'dashboard');
const INSTRUMENT_ID = 'mnist_parity';

test.beforeEach(({}, info) => test.skip(info.project.name === 'canvas2d', 'the programs require WebGPU'));
test.skip(!VIEWS_FILES.every((f) => fs.existsSync(path.join(WASM, f))), `needs the WebAssembly views in ${WASM}`);

interface ResourceVersion {
  step: number;
  serial: number;
  count: number;
  stride: number;
  width: number;
  height: number;
  format: string;
  elements?: number;
  base64: string;
}

function resourceAt(key: string, versions: ResourceVersion[], step: number, keep: number): Json {
  const at = versions.findLast((resource) => resource.step <= step);
  return {
    key, first: versions[0].step, last: versions[versions.length - 1].step,
    versions: versions.length, keep, stride: versions[0].stride, fields: [],
    bytes: versions.reduce((total, version) => total + Buffer.byteLength(version.base64, 'base64'), 0),
    ...(at ? { at } : {}),
  };
}

function stepRuns(steps: number[]): number[][] {
  const stride = (steps[1] ?? steps[0]) - steps[0];
  if (steps.every((step, index) => step === steps[0] + stride * index))
    return [[steps[0], stride, steps.length]];
  return steps.map((step) => [step, 0, 1]);
}

function onlyReads(app: MockApp): void {
  const names = app.requests.map((request) => request.name);
  expect(names).toContain('page.snapshot');
  expect(names.filter((name) => name !== 'page.snapshot' && !VIEWS_FILES.some((file) => name === `GET ${file}`))).toEqual([]);
}

async function openProgramPage(
  page: Page, instrument: string, reply: (args: Json) => Json, width: number, height: number,
): Promise<MockApp> {
  const app: MockApp = { snapshots: { [instrument]: reply }, requests: [] };
  await mockApp(page, app, WASM);
  await page.setViewportSize({ width, height });
  await openBlueprint(page, instrument);
  const canvas = page.locator('canvas');
  await expect.poll(async () => {
    await facts(page, true);
    return canvas.count();
  }, { timeout: 0, message: 'the instrument page mounts one canvas' }).toBe(1);
  return app;
}

function unchangedParts(reply: Json, args: Json): Json {
  if (args.known_blueprint === reply.result.blueprint_version) delete reply.result.blueprint;
  if (args.known_frame === reply.result.frame_version) delete reply.result.frame;
  return reply;
}

async function facts(page: Page, failOnError = false): Promise<Json> {
  return page.evaluate((failOnError) => {
    const browser = window as any;
    const state = browser.caliperBlueprint?.debugState();
    if (failOnError) {
      if (browser.caliperStats?.error) throw new Error(browser.caliperStats.error);
      if (state?.state && document.getElementById('status')?.hidden) throw new Error(state.state);
      const failed = state?.page.programs?.find((program: Json) => program.error || program.draw?.error ||
        program.state === 'refused' || program.draw?.state === 'refused' || program.draw?.state === 'stopped');
      if (failed) throw new Error(`Program ${failed.id} cannot draw: ${JSON.stringify(failed)}`);
    }
    return state?.page ?? {};
  }, failOnError);
}

async function readyPrograms(page: Page, ids: string[], panels: string[] = []): Promise<void> {
  await expect.poll(async () => {
    const state = await facts(page, true);
    return {
      programs: ids.map((id) => {
        const program = state.programs?.find((entry: Json) => entry.id === id);
        return program?.draw?.state === 'running' && program.draw.draws > 0 && program.frames >= (panels.length ? 2 : 1);
      }),
      ui: panels.map((id) => {
        const ui = state.uiPieces?.[id];
        if (ui?.errorCard || ui?.stopped) throw new Error(`Panel ${id} cannot draw: ${ui.message || ui.state}`);
        return ui?.state === 'ready' && ui.frames >= 2;
      }),
    };
  }, { timeout: 0 }).toEqual({
    programs: ids.map(() => true), ui: panels.map(() => true),
  });
}

// The native parity tool reads this same recording. Replay its panel tensors and
// retained program resources in page.snapshot form so the browser-only jobs can
// run the interactions with the original pieces.
async function openRecorded(page: Page, change?: (blueprint: Json) => void) {
  const blueprint = JSON.parse(fs.readFileSync(path.join(FIXTURE, 'blueprint.json'), 'utf8')) as Json;
  change?.(blueprint);
  const digitRing = path.join(FIXTURE, '..', 'pieces', 'digit_ring');
  const read = (file: string) => fs.readFileSync(path.join(digitRing, file), 'utf8');
  const pieces = [{
    name: 'digit_ring', version: 1, manifest: read('piece.toml'),
    files: Object.fromEntries(['common.wgsl', 'derive.wgsl', 'draw.wgsl'].map((file) => [file, read(file)])),
  }];
  const resources: Json[] = [];
  const panels = blueprint.panel.map((panel: Json) => {
    const { data } = JSON.parse(fs.readFileSync(path.join(FIXTURE, 'panels', `${panel.id}.json`), 'utf8'));
    for (const program of data?.programs ?? []) {
      for (const recorded of program.resources) {
        const { resource, version, elements, ...fields } = recorded;
        const at = { ...fields, serial: Number(version), ...(elements != null ? { elements } : {}) } as ResourceVersion;
        resources.push(resourceAt(`${program.id}/${resource}`, [at], at.step, 1));
      }
    }
    const lines: Json[] = data?.lines ?? [];
    const slots = lines.map((line, index) => tensorSlot('y', line.binding, line.y, { index }));
    if (lines.length > 0 && !data.x_index) slots.unshift(tensorSlot('x', panel.bind.x, lines[0].x));
    return panelData(panel.id, panel.primitive, slots);
  });
  const step = Math.max(...resources.map((entry) => entry.at.step));
  const fixture = { blueprint, resources, version: 'recorded', frameVersion: 'recorded' };
  const app = await openProgramPage(page, INSTRUMENT_ID, (args) => unchangedParts(snapshot(INSTRUMENT_ID, fixture.blueprint, {
    blueprint: { text: JSON.stringify(fixture.blueprint), pieces },
    blueprint_version: fixture.version,
    frame_version: fixture.frameVersion,
    frame: {
      panels, states: { digit: 0 }, cursor: { step, first: step, latest: step, live: true, playing: false, speed: 10 },
      kept_steps: [[step, 0, 1]], resources: fixture.resources, run: 'recorded-mnist',
    },
  }), args), 1280, 800);
  await readyPrograms(page, ['digit_bars', 'probe_grid']);
  return { fixture, app };
}

interface PixelCapture {
  w: number;
  h: number;
  left: number;
  top: number;
  scaleX: number;
  scaleY: number;
  px: Uint8ClampedArray;
  programs: Json[];
}

// Read the content rectangle and copy its pixels in the same animation frame.
async function pixels(page: Page, panel: string, scene?: string, requireProgram = true): Promise<JSHandle<PixelCapture>> {
  const capture = await page.evaluateHandle(({ panel, scene, requireProgram }) => new Promise<PixelCapture>((resolve, reject) => {
    const browser = window as any;
    let lastFrame: number | undefined;
    let lastPieceFrame: number | undefined;
    function captureFrame() {
      try {
        if (browser.caliperStats?.error) throw new Error(browser.caliperStats.error);
        const state = browser.caliperBlueprint.debugState().page;
        const ui = state.uiPieces?.[panel];
        const previousFrame = lastFrame;
        const previousPieceFrame = lastPieceFrame;
        lastFrame = state.frames;
        lastPieceFrame = ui?.frames;
        // Start after the module's current animation turn and require a new draw.
        if (previousFrame === undefined || state.frames === previousFrame) {
          requestAnimationFrame(captureFrame);
          return;
        }
        const content = state.panels?.[panel]?.contentRect;
        const programs = state.programs.filter((program: Json) => program.panel === panel);
        if (scene) {
          if (ui?.errorCard || ui?.stopped) throw new Error(`${panel}: ${ui.message || ui.state}`);
          const failed = requireProgram && programs.find((program: Json) =>
            program.error || program.draw?.error || ['stopped', 'refused'].includes(program.draw?.state));
          if (failed) throw new Error(`${panel}: ${JSON.stringify(failed)}`);
          // A held draw can replay the scene without publishing its widget rectangle.
          const pending = content && ui && !ui.emptyState && (!ui.published || ui.frames === previousPieceFrame);
          if (state.covered || pending) {
            requestAnimationFrame(captureFrame);
            return;
          }
        }
        const canvas = document.querySelector('canvas')!;
        const bounds = canvas.getBoundingClientRect();
        const rect = scene
          ? content && ui?.widgets.find((widget: Json) => widget.kind === 'scene' && widget.label === scene)?.rect
          : content;
        if (!rect) throw new Error(`no content rectangle for ${panel}/${scene ?? ''}`);
        const [x, y, width, height] = Array.isArray(rect) ? rect : [rect.x, rect.y, rect.w, rect.h];
        const scaleX = canvas.width / bounds.width;
        const scaleY = canvas.height / bounds.height;
        const x0 = Math.round(x * scaleX);
        const y0 = Math.round(y * scaleY);
        const w = Math.round((x + width) * scaleX) - x0;
        const h = Math.round((y + height) * scaleY) - y0;
        const probe = document.createElement('canvas');
        probe.width = w;
        probe.height = h;
        const context = probe.getContext('2d', { willReadFrequently: true })!;
        context.drawImage(canvas, x0, y0, w, h, 0, 0, w, h);
        resolve({
          w, h, left: bounds.left + x0 / scaleX, top: bounds.top + y0 / scaleY, scaleX, scaleY,
          px: context.getImageData(0, 0, w, h).data,
          programs,
        });
      } catch (error) {
        reject(error);
      }
    }
    requestAnimationFrame(captureFrame);
  }), { panel, scene, requireProgram });
  try {
    if (requireProgram) {
      const programs = await capture.evaluate((image) => image.programs);
      expect(programs.length, `${panel}: programs at capture`).toBeGreaterThan(0);
      for (const program of programs) {
        expect(program, `${panel}: ${JSON.stringify(program)}`).toMatchObject({ draw: { state: 'running' } });
        expect(program.error ?? program.draw.error).toBeUndefined();
      }
    }
    return capture;
  } catch (error) {
    await capture.dispose();
    throw error;
  }
}

test.describe(() => {
  test.describe.configure({ timeout: 0 });
  test('a digit pick reports its fields, updates local state and highlights the column with zero HTTP writes', verifyDigitPick);
});

async function verifyDigitPick({ page }: { page: Page }): Promise<void> {
  const { app } = await openRecorded(page);

  // The programs' text tables give their labels: the ring's digits and the grid's predictions, drawn over each scene.
  const labels = async (panel: string) => ((await facts(page, true)).panels?.[panel]?.labels ?? [])
    .map((label: Json) => label.text);
  await expect.poll(async () => (await labels('digits')).length, { timeout: 0 }).toBeGreaterThan(0);
  await expect.poll(async () => (await labels('samples')).length, { timeout: 0 }).toBeGreaterThan(0);
  expect(await labels('digits')).toContain('Digit 0');

  // Wait for column pixels as well as the program state, then keep that image as the baseline.
  // Coloured pixels of the columns (not the white digit labels), at most 24 at least 12 pixels apart.
  let before: JSHandle<PixelCapture> | undefined;
  let chosen: [number, number][] = [];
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
          return chosen;
        });
        if (candidates.length > 0) {
          before = image;
          chosen = candidates;
          keep = true;
        }
        return candidates.length;
      } finally {
        if (!keep) await image.dispose();
      }
    }, { timeout: 0, message: 'the digits canvas contains its rendered columns' }).toBeGreaterThan(0);
    if (!before) throw new Error('no baseline capture of the rendered columns');
    const baseline = before;
    const { left, top, scaleX, scaleY } = await baseline.evaluate(({ left, top, scaleX, scaleY }) => ({
      left, top, scaleX, scaleY,
    }));
    const waitForGesture = (down: boolean) => page.waitForFunction((down) => {
      const browser = window as any;
      const state = browser.caliperBlueprint.debugState().page;
      const bars = state.programs?.find((program: Json) => program.id === 'digit_bars');
      const error = browser.caliperStats?.error || bars?.error || bars?.draw?.error;
      if (error) throw new Error(error);
      const gesture = state.panels?.digits?.sceneGesture;
      if (!gesture || gesture.down !== down || gesture.pickPending) return null;
      return { pick: state.picks?.digits ?? null };
    }, down, { timeout: 0 });

    for (const [x, y] of chosen) {
      await page.mouse.move(left + (x + 0.5) / scaleX, top + (y + 0.5) / scaleY);
      await page.mouse.down();
      const pressed = await waitForGesture(true);
      await pressed.dispose();
      await page.mouse.up();
      // The scene applies the pick before it clears the pending readback state.
      const finished = await waitForGesture(false);
      const hit = (await finished.jsonValue())?.pick;
      await finished.dispose();
      if (hit) break;
    }
    const state = await facts(page);
    const pick = state.picks?.digits;
    expect(pick, `no pick from ${chosen.length} column clicks: ${JSON.stringify(state.picks)}`).toBeDefined();
    expect(pick.program).toBe('digit_bars');
    expect(Number.isInteger(pick.item)).toBe(true);
    const fields = Object.fromEntries(pick.program_fields);
    for (const field of ['digit', 'total', 'correct', 'errors', 'has_errors', 'accuracy', 'mean_conf'])
      expect(typeof fields[field], field).toBe('number');
    expect(state.states.digit).toBe(fields.digit);
    await expect.poll(async () => {
      const grid = (await facts(page, true)).programs.find((program: Json) => program.id === 'probe_grid');
      return grid?.params;
    }, { timeout: 0 }).toMatchObject({ page: fields.digit, only_errors: fields.has_errors });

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
    }, { timeout: 0, message: 'the picked column is drawn in its highlight colour' }).toBeGreaterThan(20);
    console.log(`pick: item ${pick.item} digit ${fields.digit} errors ${fields.errors}; ` +
      `highlight: ${changed} pixels changed, ${warm} in the highlight colour`);

    // Nothing went to the app but reads.
    onlyReads(app);
  } finally {
    await before?.dispose();
  }
}

test('a panel view_camera starts the scene camera with its angles, target and distance, as in the app', async ({ page }) => {
  test.setTimeout(120_000);
  await openRecorded(page, (blueprint) => {
    const digits = blueprint.panel.find((p: Json) => p.id === 'digits');
    digits.options.view_camera = { azimuth: 40, elevation: 25, target: [0.5, 1, -0.5], distance: 7 };
  });
  const deg = Math.PI / 180;
  await expect.poll(async () => (await facts(page)).panels?.digits?.sceneOrbit, { timeout: 10_000 })
    .toEqual([0.5, 1, -0.5, 7, expect.any(Number), expect.any(Number)]);
  const orbit = (await facts(page)).panels.digits.sceneOrbit as number[];
  expect(orbit[4]).toBeCloseTo(40 * deg, 9);
  expect(orbit[5]).toBeCloseTo(25 * deg, 9);
});

test('removing the last program clears its draw and resources on the shared canvas', async ({ page }) => {
  const { fixture } = await openRecorded(page);
  const { blueprint, resources } = fixture;

  fixture.blueprint = { ...blueprint, program: blueprint.program.filter((program: Json) => program.panel !== 'digits') };
  fixture.resources = resources.filter((resource) => !resource.key.startsWith('digit_bars/'));
  fixture.version = fixture.frameVersion = 'removed-program';
  await expect.poll(async () => {
    const state = await facts(page);
    return {
      version: state.blueprintVersion,
      digitsDraw: state.programs?.some((program: Json) => program.id === 'digit_bars'),
      digitsLabels: state.panels?.digits?.labels?.length ?? 0,
      digitsFrames: state.panels?.digits?.sceneFrames ?? 0,
      samplesDraw: state.programs?.find((program: Json) => program.id === 'probe_grid')?.draw?.state,
    };
  }).toEqual({ version: 'removed-program', digitsDraw: false, digitsLabels: 0, digitsFrames: 0, samplesDraw: 'running' });
  await expect(page.locator('canvas')).toBeVisible();
  const empty = await pixels(page, 'digits', undefined, false);
  try {
    expect(await empty.evaluate((image) => {
      for (let i = 0; i < image.px.length; i += 4) {
        const rgb = [image.px[i], image.px[i + 1], image.px[i + 2]];
        if (Math.max(...rgb) - Math.min(...rgb) > 50 && Math.max(...rgb) > 120) return true;
      }
      return false;
    }), 'the shared canvas no longer contains colored bars in the digits panel').toBe(false);
  } finally {
    await empty.dispose();
  }

  fixture.blueprint = blueprint;
  fixture.resources = resources;
  fixture.version = fixture.frameVersion = 'restored-program';
  await readyPrograms(page, ['digit_bars', 'probe_grid']);
});

test('a resource replacement at the same step changes the dashboard pixels', async ({ page }) => {
  const { fixture } = await openRecorded(page);
  const before = await pixels(page, 'samples');
  try {
    const originalStep = await before.evaluate((image) => image.programs[0].draw.resource_step);
    const atlas = fixture.resources.find((resource) => resource.key === 'probe_grid/atlas')!;
    const replacement = structuredClone(atlas);
    const bytes = Buffer.from(replacement.at.base64, 'base64');
    for (let offset = 0; offset < bytes.length; offset += 4) {
      bytes[offset] = 255 - bytes[offset];
      bytes[offset + 1] = 255 - bytes[offset + 1];
      bytes[offset + 2] = 255 - bytes[offset + 2];
    }
    replacement.at.base64 = bytes.toString('base64');
    replacement.at.serial = Math.max(...fixture.resources.map((resource) => resource.at.serial)) + 1;
    fixture.resources = fixture.resources.map((resource) => resource === atlas ? replacement : resource);
    fixture.frameVersion = 'same-step-replacement';
    await expect.poll(async () => {
      const after = await pixels(page, 'samples');
      try {
        expect(await after.evaluate((image) => image.programs[0].draw.resource_step)).toBe(originalStep);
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

const QUAD_VERTEX_WGSL = `struct QuadOut {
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

`;

const CHANNEL_PROBE_DRAW_WGSL = `${QUAD_VERTEX_WGSL}@fragment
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

function attachDrawProbe(blueprint: Json, panel: string, params: Json, manifest: Json = CHANNEL_PROBE_MANIFEST,
  draw = CHANNEL_PROBE_DRAW_WGSL): void {
  const body = `caliper-piece/1\n${JSON.stringify(manifest)}\n--- draw.wgsl ${Buffer.byteLength(draw)}\n${draw}`;
  const hash = `sha256:${createHash('sha256').update(body).digest('hex')}`;
  (blueprint.piece ??= []).push({ ...manifest, files: { draw } });
  (blueprint.program ??= []).push({ id: 'probe', panel, params, piece: { name: manifest.name, version: 1, from: 'inline', hash } });
}

function swatchResource(step: number, rgba: [number, number, number, number], serial = step + 1): ResourceVersion {
  const bytes = Buffer.alloc(16);
  rgba.forEach((channel, index) => bytes.writeFloatLE(channel, index * 4));
  return { step, serial, count: 1, stride: 16, width: 0, height: 0, format: '', base64: bytes.toString('base64') };
}

interface ProbeHistory {
  version: string;
  run: string;
  step: number;
  live: boolean;
  resources: ResourceVersion[];
}

function probeReply(instrument: string, blueprint: Json, states: Json, history: ProbeHistory, args: Json, keep = 16): Json {
  const steps = history.resources.map((resource) => resource.step);
  const first = steps[0];
  const latest = steps[steps.length - 1];
  const at = args.cursor_step ?? (args.cursor_step === null || history.live ? latest : history.step);
  return unchangedParts(snapshot(instrument, blueprint, {
    frame_version: `${history.version}:${args.cursor_step === undefined ? 'follow' : args.cursor_step}`,
    frame: {
      panels: blueprint.panel.map((panel: Json) => panelData(panel.id, panel.primitive)),
      states, run: history.run, page_step: args.cursor_step,
      cursor: { step: history.step, first, latest, live: history.live, playing: false, speed: 10 },
      kept_steps: stepRuns(steps), resources: [resourceAt('probe/swatch', history.resources, at, keep)],
    },
  }), args);
}

test('a finished workspace with a busy panel keeps the accepted programs until its instrument draws', async ({ page }) => {
  test.setTimeout(0);
  const makeBlueprint = (program: string) => {
    const blueprint: Json = {
      caliper_blueprint: 4,
      instrument: { title: 'Workspace Display' },
      source: [{ id: 'probe_data', catalog: 'live:probe' }],
      panel: [{ id: 'view', primitive: 'scene' }, { id: 'details', primitive: 'text', options: { text: 'Details' } }],
    };
    attachDrawProbe(blueprint, 'view', { gain: 1, invert: 0 });
    blueprint.program[0].id = program;
    return blueprint;
  };
  const first = makeBlueprint('probe');
  const second = makeBlueprint('replacement_probe');
  const reply = (workspace: string, version: string, busy: boolean, args: Json) => {
    const original = workspace === 'a';
    const history = { version, run: 'same-run', step: 10, live: true, resources: [swatchResource(10, [1, 0, 0, 1])] };
    const answer = probeReply(INSTRUMENT_ID, original ? first : second, {}, history, {});
    answer.result.blueprint_version = workspace;
    const frame = answer.result.frame;
    frame.workspace_generation = workspace;
    frame.load = { state: 'finished', shaders: busy ? [0, 1] : null };
    if (!original) frame.resources[0].key = 'replacement_probe/swatch';
    if (busy) frame.panels[1] = panelData('details', 'text', [], {
      generation: 2, error: { code: 'resolve.busy', message: 'A loader is running.', where: 'worker' },
    });
    else if (!original) frame.panels[1].generation = 3;
    return unchangedParts(answer, args);
  };
  let answer = (args: Json) => reply('a', 'accepted', false, args);
  await mockApp(page, { session: true, snapshots: { '': (args) => answer(args) }, requests: [] });
  await openBlueprint(page, INSTRUMENT_ID);
  const active = async (version: string) => {
    await page.waitForFunction((wanted) => {
      const app = (window as any).caliperBlueprint?.debugState();
      return app?.page.frameVersion === `${wanted}:follow` && !app.page.covered &&
        app.page.programs.some((program: Json) => program.draw?.state === 'running') &&
        !(document.querySelector('#drawing') as HTMLElement).inert;
    }, version, { timeout: 0 });
  };
  await active('accepted');
  await page.evaluate(() => (window as any).caliperBlueprint.setLayoutLocked(true));
  const canvas = await page.locator('#canvas').elementHandle();

  // Observe a canvas submission after the busy replacement reaches the renderer.
  const watchStagedDraw = () => page.evaluate(() => {
    const browser = window as any;
    delete browser.stagedDraw;
    const acquire = GPUCanvasContext.prototype.getCurrentTexture;
    const submit = GPUQueue.prototype.submit;
    let staged = false;
    GPUCanvasContext.prototype.getCurrentTexture = function () {
      const texture = acquire.call(this);
      staged = this.canvas === document.querySelector('#canvas') && browser.caliperBlueprint.debugState().page.replacing;
      return texture;
    };
    GPUQueue.prototype.submit = function (commands) {
      submit.call(this, commands);
      if (!staged) return;
      staged = false;
      GPUCanvasContext.prototype.getCurrentTexture = acquire;
      GPUQueue.prototype.submit = submit;
      queueMicrotask(() => { browser.stagedDraw = browser.caliperBlueprint.debugState(); });
    };
  });
  const staged = async () => {
    const observed = await page.waitForFunction(() => (window as any).stagedDraw, null, { timeout: 0 });
    const state = await observed.jsonValue();
    await observed.dispose();
    expect(state.page.workspaceGeneration).toBe('a');
    expect(state.page.covered).toBe(true);
    expect(state.page.terminalCover).toBe(false);
    expect(state.layoutLocked).toBe(true);
    expect(state.page.programs.map((program: Json) => program.id)).toEqual(['probe']);
  };
  const stageBusyWorkspace = async () => {
    // Keep the accepted page covered before the complete replacement arrives.
    // Its first submission can then exercise the runtime's busy panel cover.
    answer = (args) => {
      const pending = reply('b', 'incomplete', false, args);
      pending.result.frame.panels.pop();
      return pending;
    };
    await page.waitForFunction(() => (window as any).caliperBlueprint.debugState().page.covered, null, { timeout: 0 });
    await watchStagedDraw();
    answer = (args) => reply('b', 'busy', true, args);
    await staged();
  };

  await stageBusyWorkspace();
  answer = (args) => reply('a', 'accepted', false, args);
  await active('accepted');
  const recovered = await facts(page, true);
  expect(recovered.layoutLocked).toBe(true);
  expect(recovered.programs.map((program: Json) => [program.id, program.draw.resource_step])).toEqual([['probe', 10]]);

  await stageBusyWorkspace();
  answer = (args) => reply('b', 'ready', false, args);
  await active('ready');
  const ready = await facts(page, true);
  expect(ready.workspaceGeneration).toBe('b');
  expect(ready.layoutLocked).toBe(false);
  expect(ready.programs.map((program: Json) => program.id)).toEqual(['replacement_probe']);
  expect(await canvas?.evaluate((element) => element === document.querySelector('#canvas'))).toBe(true);
});

async function sampleSceneRgb(
  page: Page, panel: string, fracX: number, fracY: number, scene?: string, requireProgram = true,
): Promise<[number, number, number]> {
  const cap = await pixels(page, panel, scene, requireProgram);
  try {
    return await cap.evaluate((img, [fx, fy]) => {
      const x = Math.min(img.w - 1, Math.floor(img.w * fx));
      const y = Math.min(img.h - 1, Math.floor(img.h * fy));
      const i = 4 * (y * img.w + x);
      return [img.px[i], img.px[i + 1], img.px[i + 2]] as [number, number, number];
    }, [fracX, fracY] as [number, number]);
  } finally {
    await cap.dispose();
  }
}

async function clickUiWidget(page: Page, panel: string, label: string, kind: 'button' | 'scene' = 'button'): Promise<void> {
  const match = await page.waitForFunction(({ panel, label, kind }) => {
    const canvas = document.querySelector('canvas');
    const ui = (window as any).caliperBlueprint?.debugState().page.uiPieces?.[panel];
    const widget = ui?.widgets.find((item: Json) => item.kind === kind && item.label === label);
    if (!canvas || !widget) return null;
    const bounds = canvas.getBoundingClientRect();
    const [x, y, w, h] = widget.rect;
    return { x: bounds.left + x + w / 2, y: bounds.top + y + h / 2 };
  }, { panel, label, kind });
  try {
    const target = (await match.jsonValue())!;
    await page.mouse.click(target.x, target.y, { delay: 40 });
    await page.mouse.move(1, 1);
  } finally {
    await match.dispose();
  }
}

function cursorLabel(step: number, live: boolean, playing: boolean): string {
  return `Cursor ${step} live=${live} playing=${playing}`;
}

async function expectCursor(
  page: Page, step: number, live: boolean, panels: string[],
  { playing = false, shownStep = null }: { playing?: boolean; shownStep?: number | null } = {},
): Promise<void> {
  const wanted = { step, live, playing };
  const label = cursorLabel(step, live, playing);
  await expect.poll(async () => {
    const state = await facts(page);
    return {
      cursor: state.cursor,
      panes: panels.map((id) => ({
        label: state.uiPieces?.[id]?.widgets?.find((widget: Json) => widget.label === label)?.label,
        shownStep: state.uiPieces?.[id]?.shownStep,
        errorCard: state.uiPieces?.[id]?.errorCard,
      })),
      resource: state.programs?.find((program: Json) => program.id === 'probe')?.draw?.resource_step,
    };
  }, { timeout: 10_000 }).toMatchObject({
    cursor: wanted, panes: panels.map(() => ({ label, shownStep, errorCard: false })), resource: step,
  });
}

test('page-local UI state.set updates WGSL numeric and boolean params on the next frame with zero HTTP writes', async ({ page }) => {
  test.setTimeout(120_000);
  const pageErrors: string[] = [];
  page.on('pageerror', (e) => pageErrors.push(e.message));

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
    layout: { split: 'horizontal', ratio: 0.4, children: ['ctrl', 'view'] },
  };
  attachUiPiece(blueprint, 'ctrl', uiScript);
  attachDrawProbe(blueprint, 'view', { gain: { state: 'gain', default: 0.5 }, invert: { state: 'invert', default: 0 } });
  const states = { gain: 0.5, invert: false };
  const history = { version: 'state', run: 'probe-1', step: 10, live: true, resources: [swatchResource(10, [1, 0, 0, 1])] };
  const app = await openProgramPage(page, instId, (args) => probeReply(instId, blueprint, states, history, args), 960, 540);
  await readyPrograms(page, ['probe'], ['ctrl']);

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
  await expect.poll(async () => {
    const state = await facts(page);
    return [state.states?.gain, state.programs?.find((program: Json) => program.id === 'probe')?.params?.gain];
  }, { timeout: 10_000 }).toEqual([1, 1]);

  const rgbGain = await sampleSceneRgb(page, 'view', 0.25, 0.5);
  expect(rgbGain[0]).toBeGreaterThan(235);
  expect(rgbGain[1]).toBeLessThan(15);
  expect(rgbGain[2]).toBeLessThan(15);

  // 2. Click "Invert On" -> boolean state.set("invert", true) converts to 1 and flips red -> cyan (~0, 255, 255).
  await clickUiWidget(page, 'ctrl', 'Invert On');
  await expect.poll(async () => {
    const state = await facts(page);
    return [state.states?.invert, state.programs?.find((program: Json) => program.id === 'probe')?.params?.invert];
  }, { timeout: 10_000 }).toEqual([true, 1]);

  const rgbInv = await sampleSceneRgb(page, 'view', 0.25, 0.5);
  expect(rgbInv[0]).toBeLessThan(15);
  expect(rgbInv[1]).toBeGreaterThan(235);
  expect(rgbInv[2]).toBeGreaterThan(235);

  // Zero HTTP write commands sent to server (only viewer reads and WASM asset fetches).
  onlyReads(app);
  expect(pageErrors).toEqual([]);
});

test('page-local UI cursor.set, cursor.step, and cursor.follow scrub retained shader resources with zero HTTP writes', async ({ page }) => {
  test.setTimeout(120_000);
  const pageErrors: string[] = [];
  page.on('pageerror', (e) => pageErrors.push(e.message));

  const scrubUiScript = `--!strict
local function draw(_ctx: UiContext): ()
    local cur = cursor.get()
    if not cur.has_history or cur.first ~= 10 or cur.latest ~= 30 or #cur.steps ~= 3 then
        error(string.format("unexpected cursor info first=%d latest=%d len=%d", cur.first, cur.latest, #cur.steps))
    end
    ui.small_button(string.format("Cursor %d live=%s playing=%s", cur.step, tostring(cur.live), tostring(cur.playing)))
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
    ui.small_button(string.format("Cursor %d live=%s playing=%s", cur.step, tostring(cur.live), tostring(cur.playing)))
end
return { draw = draw }
`;

  const instId = 'channel_cursor_scrub';
  const blueprint: Json = {
    caliper_blueprint: 4,
    instrument: { title: 'Continuous Cursor Scrubbing' },
    panel: [
      { id: 'scrubber', primitive: 'ui', title: 'Scrubber' },
      { id: 'mirror', primitive: 'ui', title: 'Mirror' },
      { id: 'view', primitive: 'scene', title: 'Scene' },
    ],
    layout: {
      split: 'horizontal', ratio: 0.45,
      children: [{ split: 'vertical', ratio: 0.65, children: ['scrubber', 'mirror'] }, 'view'],
    },
  };
  attachUiPiece(blueprint, 'scrubber', scrubUiScript);
  attachUiPiece(blueprint, 'mirror', mirrorUiScript);
  attachDrawProbe(blueprint, 'view', { gain: 1, invert: 0 });
  const history = {
    version: 'scrub', run: 'probe-1', step: 30, live: true,
    resources: [
      swatchResource(10, [1, 0, 0, 1]),
      swatchResource(20, [0, 1, 0, 1]),
      swatchResource(30, [0, 0, 1, 1]),
    ],
  };
  const app = await openProgramPage(page, instId, (args) => probeReply(instId, blueprint, {}, history, args), 960, 540);
  await readyPrograms(page, ['probe'], ['scrubber', 'mirror']);

  // Initial live state (step 30): left half blue (0, 0, 255), right half (30/40, 30/40, live=1).
  await expectCursor(page, 30, true, ['scrubber', 'mirror']);
  expect((await facts(page)).cursor).toMatchObject({ step: 30, first: 10, latest: 30, live: true, keptSteps: [10, 20, 30] });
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
  await expectCursor(page, 10, false, ['scrubber', 'mirror']);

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
  await expectCursor(page, 20, false, ['scrubber', 'mirror']);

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
  await expectCursor(page, 30, true, ['scrubber', 'mirror']);

  const leftFollow = await sampleSceneRgb(page, 'view', 0.25, 0.5);
  const rightFollow = await sampleSceneRgb(page, 'view', 0.75, 0.5);
  expect(leftFollow[0]).toBeLessThan(15);
  expect(leftFollow[1]).toBeLessThan(15);
  expect(leftFollow[2]).toBeGreaterThan(235);
  expect(rightFollow[0]).toBeGreaterThan(175);
  expect(rightFollow[1]).toBeGreaterThan(175);
  expect(rightFollow[2]).toBeGreaterThan(235);

  // Zero HTTP write commands sent to server (only viewer reads and WASM asset fetches).
  onlyReads(app);
  expect(pageErrors).toEqual([]);
});

test('page-local cursor.set({ playing = true }), live resume after cursor.follow(), and run restart update UI and WGSL { state: cursor }', async ({ page }) => {
  test.setTimeout(120_000);
  const pageErrors: string[] = [];
  page.on('pageerror', (e) => pageErrors.push(e.message));

  const cursorBoundManifest = {
    ...CHANNEL_PROBE_MANIFEST,
    name: 'cursor_param_probe',
    params: [
      { max: 100, min: 0, name: 'cursor_step' },
      { max: 1, min: 0, name: 'cursor_live', type: 'u32' },
    ],
  };

  const cursorBoundDrawWgsl = `${QUAD_VERTEX_WGSL}@fragment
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

  const scrubUiScript = `--!strict
local function draw(_ctx: UiContext): ()
    local cur = cursor.get()
    ui.small_button(string.format("Cursor %d live=%s playing=%s", cur.step, tostring(cur.live), tostring(cur.playing)))
    if ui.button("Play", 120, 26) then
        cursor.set({ playing = true, speed = 0.1 })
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
    ui.small_button(string.format("Cursor %d live=%s playing=%s", cur.step, tostring(cur.live), tostring(cur.playing)))
end
return { draw = draw }
`;

  const instId = 'channel_cursor_live_resume';
  const blueprint: Json = {
    caliper_blueprint: 4,
    instrument: { title: 'Live Resume and Playback' },
    panel: [
      { id: 'scrubber', primitive: 'ui', title: 'Scrubber' },
      { id: 'mirror', primitive: 'ui', title: 'Mirror' },
      { id: 'view', primitive: 'scene', title: 'Scene' },
    ],
    program: [{ id: 'mirror_prog', panel: 'mirror', params: { p_step: { state: 'cursor' } } }],
    layout: {
      split: 'horizontal', ratio: 0.45,
      children: [{ split: 'vertical', ratio: 0.65, children: ['scrubber', 'mirror'] }, 'view'],
    },
  };
  attachUiPiece(blueprint, 'scrubber', scrubUiScript);
  attachUiPiece(blueprint, 'mirror', mirrorUiScript, { params: [{ name: 'p_step' }] });
  attachDrawProbe(blueprint, 'view', {
    cursor_step: { state: 'cursor' }, cursor_live: { state: 'cursor', field: 'live' },
  }, cursorBoundManifest, cursorBoundDrawWgsl);
  const history: ProbeHistory = {
    version: 'first-run', run: 'probe-1', step: 30, live: true,
    resources: [
      swatchResource(10, [1, 0, 0, 1]), swatchResource(20, [0, 1, 0, 1]), swatchResource(30, [0, 0, 1, 1]),
    ],
  };
  const app = await openProgramPage(page, instId, (args) => probeReply(instId, blueprint, {}, history, args), 960, 540);
  await readyPrograms(page, ['probe'], ['scrubber', 'mirror']);

  // Playback detaches from the live cursor, and its flag reaches both UI pieces and the shader.
  await clickUiWidget(page, 'scrubber', 'Play');
  await expectCursor(page, 30, false, ['scrubber', 'mirror'], { playing: true });
  const rightPlay = await sampleSceneRgb(page, 'view', 0.75, 0.5);
  expect(rightPlay[2]).toBeLessThan(15);
  const afterPlayFrames = await facts(page);
  for (const panel of ['scrubber', 'mirror']) {
    expect(afterPlayFrames.uiPieces[panel].widgets).toEqual(expect.arrayContaining([
      expect.objectContaining({ label: cursorLabel(30, false, true) }),
    ]));
  }

  await clickUiWidget(page, 'scrubber', 'Step 10');
  await expectCursor(page, 10, false, ['scrubber', 'mirror']);

  // Eviction advances the floor of the same run while the page holds step 10.
  const beforeEviction = app.requests.length;
  history.resources = history.resources.slice(1);
  history.version = 'evicted';
  await expectCursor(page, 20, false, ['scrubber', 'mirror']);
  expect(app.requests.slice(beforeEviction).some(
    (request) => request.name === 'page.snapshot' && request.args.cursor_step === 20,
  )).toBe(true);

  await clickUiWidget(page, 'scrubber', 'Follow Live');
  await expectCursor(page, 30, true, ['scrubber', 'mirror']);

  // The next live step updates both UI pieces and both WGSL inputs.
  history.resources.push(swatchResource(40, [1, 1, 0, 1]));
  history.step = 40;
  history.version = 'live-40';
  await expectCursor(page, 40, true, ['scrubber', 'mirror']);

  const left40 = await sampleSceneRgb(page, 'view', 0.25, 0.5);
  const right40 = await sampleSceneRgb(page, 'view', 0.75, 0.5);
  expect(left40[0]).toBeGreaterThan(235);
  expect(left40[1]).toBeGreaterThan(235);
  expect(left40[2]).toBeLessThan(15);
  expect(right40[0]).toBeGreaterThan(235); // params.cursor_step == 40
  expect(right40[1]).toBeGreaterThan(235); // caliper_view.step.x == 40
  expect(right40[2]).toBeGreaterThan(235); // params.cursor_live == 1

  // A new run drops the old cursor scope and draws its first resource.
  history.run = 'probe-2';
  history.step = 0;
  history.resources = [swatchResource(0, [0, 1, 1, 1], 42)];
  history.version = 'restarted';
  await expectCursor(page, 0, true, ['scrubber', 'mirror']);
  expect((await facts(page)).frameVersion).toBe('restarted:follow');
  const leftRestart = await sampleSceneRgb(page, 'view', 0.25, 0.5);
  const rightRestart = await sampleSceneRgb(page, 'view', 0.75, 0.5);
  expect(leftRestart[0]).toBeLessThan(15);
  expect(leftRestart[1]).toBeGreaterThan(235);
  expect(leftRestart[2]).toBeGreaterThan(235);
  expect(rightRestart[0]).toBeLessThan(15);
  expect(rightRestart[1]).toBeLessThan(15);
  expect(rightRestart[2]).toBeGreaterThan(235);

  onlyReads(app);
  expect(pageErrors).toEqual([]);
});

// ---- Embedded GPU scene views inside UI panels (scene.* and [draw] programs on ui panels) ----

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
    ui.small_button(string.format("Pick %s:%d", ent, idx))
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
    layout: 'viewer',
  };
  attachUiPiece(blueprint, 'viewer', uiScript);
  const app = await openProgramPage(page, instId, (args) => unchangedParts(snapshot(instId, blueprint, {
    frame: {
      panels: [panelData('viewer', 'ui')],
      states: { picked_idx: -1, picked_ent: '' },
    },
  }), args), 640, 480);
  await readyPrograms(page, [], ['viewer']);
  await expect.poll(async () => {
    const ui = (await facts(page)).uiPieces?.viewer;
    return [ui?.sceneViewsDrawn, ui?.widgets?.some((widget: Json) => widget.kind === 'scene' && widget.label === 'tour')];
  }).toEqual([1, true]);

  // 1. Center (world 0, 0): red GPU points@1 disc.
  await expect.poll(async () => {
    const [r, g, b] = await sampleSceneRgb(page, 'viewer', 0.5, 0.5, 'tour', false);
    return r > 180 && g < 90 && b < 90;
  }, { timeout: 15_000, message: 'red GPU points@1 disc at viewport center' }).toBe(true);

  // 2. Right side (world 0.65, 0 -> fracX = (0.65 / (4/3) + 1) / 2 = 0.74375): green GPU lines@1 segment.
  await expect.poll(async () => {
    const [r, g, b] = await sampleSceneRgb(page, 'viewer', 0.74375, 0.5, 'tour', false);
    return g > 160 && r < 100 && b < 110;
  }, { timeout: 10_000, message: 'green GPU lines@1 segment at world (0.65, 0)' }).toBe(true);

  // 3. Left side (world -0.5, 0 -> fracX = (-0.5 / (4/3) + 1) / 2 = 0.3125): blue scene.draw_circle_filled overlay.
  await expect.poll(async () => {
    const [r, g, b] = await sampleSceneRgb(page, 'viewer', 0.3125, 0.5, 'tour', false);
    return b > 180 && r < 90 && g > 70 && g < 170;
  }, { timeout: 10_000, message: 'blue scene.draw_circle_filled overlay at world (-0.5, 0)' }).toBe(true);

  // 3b. Top-left viewport-local border (x=52/320=0.1625, y=12/240=0.05): yellow scene.draw_rect border pixels.
  await expect.poll(async () => {
    const [r, g, b] = await sampleSceneRgb(page, 'viewer', 52 / 320, 12 / 240, 'tour', false);
    return r > 200 && g > 170 && b < 80;
  }, { timeout: 10_000, message: 'yellow scene.draw_rect border pixels at viewport-local (52, 12)' }).toBe(true);

  // 4. Click viewport center -> WebGPU FramePick resolves inp.pick (index == 0, entity == "pts").
  await clickUiWidget(page, 'viewer', 'tour', 'scene');
  await expect.poll(async () => {
    const state = await facts(page);
    return {
      values: state.states,
      widget: state.uiPieces?.viewer?.widgets?.find((item: Json) => item.label === 'Pick pts:0')?.label,
    };
  }, { timeout: 15_000 }).toMatchObject({ values: { picked_idx: 0, picked_ent: 'pts' }, widget: 'Pick pts:0' });

  const finalUi = (await facts(page)).uiPieces.viewer;
  expect(finalUi.errorCard).toBe(false);
  expect(finalUi.commandsQueued).toBe(0);
  onlyReads(app);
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
  const uiScript = `--!strict
local function draw(_ctx: UiContext): ()
    local raw_gain = state.get("gain")
    local g: number = if type(raw_gain) == "number" then raw_gain else 0.5
    local cur = cursor.get()
    ui.text_mono(string.format("gain=%.2f", g))
    ui.small_button(string.format("Cursor %d live=%s playing=%s", cur.step, tostring(cur.live), tostring(cur.playing)))
    if ui.button("Max Gain", 120, 26) then
        state.set("gain", 1.0)
    end
    ui.same_line()
    if ui.button("Step 10", 120, 26) then
        cursor.set(10)
    end
    ui.same_line()
    if ui.button("Step 1", 82, 26) then
        cursor.set(1)
    end
    ui.same_line()
    if ui.button("Next", 72, 26) then
        cursor.step(1)
    end
    ui.same_line()
    if ui.button("Previous", 86, 26) then
        cursor.step(-1)
    end
    if scene.begin("shader_vp", 320, 200, { interactive = false, program = "probe" }) then
        scene.finish()
    end
end
return { draw = draw }
`;

  const instId = 'ui_embedded_draw_program';
  const blueprint: Json = {
    caliper_blueprint: 4,
    instrument: { title: 'UI Embedded Draw Program' },
    state: [{ id: 'gain', type: 'number', default: 0.5, min: 0, max: 1 }],
    panel: [{ id: 'combo', primitive: 'ui', title: 'Combo Panel' }],
    layout: 'combo',
  };
  attachUiPiece(blueprint, 'combo', uiScript);
  attachDrawProbe(blueprint, 'combo', { gain: { state: 'gain', default: 0.5 }, invert: 0 }, drawManifest);
  const history: ProbeHistory = {
    version: 'embedded', run: 'embedded-run', step: 20, live: false,
    resources: retainedSteps.map((step) => swatchResource(step, step === 10 ? [0, 1, 0, 1] : [1, 0, 0, 1])),
  };
  const app = await openProgramPage(page, instId,
    (args) => probeReply(instId, blueprint, { gain: 0.5 }, history, args, retainedSteps.length), 640, 480);
  await readyPrograms(page, ['probe'], ['combo']);
  await expect.poll(async () => (await facts(page)).uiPieces?.combo?.sceneViewsDrawn).toBe(1);

  // Initial: step 20 red * 0.5 => (~128, 0, 0) on the left half of shader_vp.
  await expect.poll(async () => {
    const [r, g, b] = await sampleSceneRgb(page, 'combo', 0.25, 0.5, 'shader_vp');
    return r > 100 && r < 160 && g < 15 && b < 15;
  }, { timeout: 10_000, message: 'initial embedded shader renders red * 0.5' }).toBe(true);

  // 1. Click "Max Gain" -> state.set("gain", 1.0) updates embedded WebGPU shader pixels to full red (~255, 0, 0).
  await clickUiWidget(page, 'combo', 'Max Gain');
  await expect.poll(async () => {
    const state = await facts(page);
    return [state.states?.gain, state.programs?.find((program: Json) => program.id === 'probe')?.params?.gain];
  }, { timeout: 10_000 }).toEqual([1, 1]);

  await expect.poll(async () => {
    const [r, g, b] = await sampleSceneRgb(page, 'combo', 0.25, 0.5, 'shader_vp');
    return r > 235 && g < 15 && b < 15;
  }, { timeout: 10_000, message: 'state.set(gain, 1.0) updates embedded shader pixels to full red' }).toBe(true);

  // 2. Click "Step 10" -> same-WASM-instance cursor.set(10) scrubs embedded shader immediately to green (~0, 255, 0).
  await clickUiWidget(page, 'combo', 'Step 10');
  await expectCursor(page, 10, false, ['combo'], { shownStep: 10 });

  await expect.poll(async () => {
    const [r, g, b] = await sampleSceneRgb(page, 'combo', 0.25, 0.5, 'shader_vp');
    return r < 15 && g > 235 && b < 15;
  }, { timeout: 10_000, message: 'cursor.set(10) scrubs embedded shader pixels to green' }).toBe(true);

  // Observe the module's own facts on every animation frame across each scrub.
  const observer = await page.evaluateHandle(() => {
    const frames: { frame: number; cursor: number; state: string; shown: number | null;
      partial: boolean; held: boolean; resource: number | null }[] = [];
    let pending = requestAnimationFrame(function sample() {
      const state = (window as any).caliperBlueprint.debugState().page;
      const ui = state.uiPieces?.combo;
      if (ui && state.frames !== frames.at(-1)?.frame) {
        const program = state.programs.find((entry: Json) => entry.id === 'probe');
        frames.push({ frame: state.frames, cursor: state.cursor.step, state: ui.state, shown: ui.shownStep,
          partial: ui.partialFrame, held: ui.keptLastGoodFrame, resource: program?.draw?.resource_step ?? null });
      }
      pending = requestAnimationFrame(sample);
    });
    return { frames, stop: () => cancelAnimationFrame(pending) };
  });
  try {
    let previous = 10;
    let afterFrame = (await facts(page)).frames;
    const scrubs = [...retainedSteps, ...retainedSteps.slice(0, -1).reverse()];
    for (const [index, requested] of scrubs.entries()) {
      const action = index === 0 ? 'Step 1' : (requested > previous ? 'Next' : 'Previous');
      await clickUiWidget(page, 'combo', action);
      const complete = await page.waitForFunction(({ observed, requested, afterFrame }) => observed.frames.find((entry) =>
        entry.frame > afterFrame && entry.cursor === requested && entry.state === 'ready' && entry.shown === requested)?.frame,
      { observed: observer, requested, afterFrame }, { timeout: 10_000 });
      const throughFrame = await complete.jsonValue() as number;
      await complete.dispose();
      const frames = await observer.evaluate(({ frames }, { afterFrame, throughFrame }) =>
        frames.filter(({ frame }) => frame > afterFrame && frame <= throughFrame), { afterFrame, throughFrame });
      const firstRequest = frames.findIndex((frame) => frame.cursor === requested);
      expect(firstRequest, `the input frame for step ${requested}`).toBeGreaterThanOrEqual(0);
      const firstComplete = frames.findIndex((frame, index) =>
        index >= firstRequest && frame.shown === requested && frame.state === 'ready');
      expect(firstComplete, `the first complete frame for step ${requested}`).toBeGreaterThanOrEqual(firstRequest);
      const input = frames[firstRequest];
      // The draw that emits cursor.set/step can still be the prior complete frame.
      const firstChecked = input.state === 'ready' && input.shown === previous ? firstRequest + 1 : firstRequest;
      for (let index = firstChecked; index < firstComplete; index++) {
        const frame = frames[index];
        if (index > firstRequest) expect(frame.frame).toBe(frames[index - 1].frame + 1);
        expect(frame).toMatchObject({ shown: previous, partial: false, held: true });
        expect([previous, requested]).toContain(frame.resource);
      }
      const published = frames[firstComplete];
      if (firstComplete > firstRequest) expect(published.frame).toBe(frames[firstComplete - 1].frame + 1);
      expect(published).toMatchObject({ state: 'ready', shown: requested, partial: false, held: false, resource: requested });
      previous = requested;
      afterFrame = throughFrame;
    }
  } finally {
    await observer.evaluate(({ stop }) => stop());
    await observer.dispose();
  }

  const finalUi = (await facts(page)).uiPieces.combo;
  expect(finalUi.errorCard).toBe(false);
  expect(finalUi.commandsQueued).toBe(0);
  onlyReads(app);
  expect(pageErrors).toEqual([]);
});
