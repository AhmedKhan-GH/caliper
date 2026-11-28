// The programs of the blueprint page on the recorded MNIST dashboard (tests/draw_parity/dashboard), against the mock of
// the app: a click on a column of the digit ring picks it in the WebAssembly views and the page gets the item's
// fields, as the app's pick event carries them; the panel's `select` writes the digit into the page's own copy of the
// state, the probe grid's program, whose params read that state and the ring's selection, takes the new values, and
// the picked column draws highlighted, because the linked selection reaches the programs. Nothing goes to the app: the
// viewer may not run state.set or selection.set, so the selection stays in the page. The programs' text tables give
// their labels, and a panel's view_camera starts the scene's camera as in the app. Needs WebGPU.

import { test, expect, type JSHandle, type Page } from '@playwright/test';
import fs from 'node:fs';
import path from 'node:path';
import { mockApp, openBlueprint, VIEWS_FILES, type Json, type MockApp } from './blueprint-mock.js';
import { REPO } from './util.js';

const WASM = process.env.CALIPER_WASM_DIR ?? path.join(REPO, 'python', 'caliper', '_web');
const FIXTURE = path.join(REPO, 'tests', 'draw_parity', 'dashboard');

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
  const app: MockApp = { blueprints: { [blueprint.instrument.id]: blueprint }, data: { [blueprint.instrument.id]: data }, requests: [] };
  await mockApp(page, app, WASM);
  await page.setViewportSize({ width: 1280, height: 800 });
  await openBlueprint(page, blueprint.instrument.id);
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
  const { blueprint, app } = await openRecorded(page);
  const panels = app.data[blueprint.instrument.id];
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
  const { blueprint, app } = await openRecorded(page);
  const before = await pixels(page, 'samples');
  try {
    const changed = structuredClone(app.data[blueprint.instrument.id].samples);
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
    app.data[blueprint.instrument.id].samples = changed;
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
