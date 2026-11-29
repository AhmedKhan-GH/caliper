// 3-D points in both browser renderers, the element's own TypeScript view
// (renderer="ts", which draws with Canvas 2D in every project) and Caliper's
// views compiled to WebAssembly (renderer="wasm", on WebGPU, in the projects
// that have an adapter), fed the same fixed scene by mock_server.py --scene:
// the box with its ticks, the default camera, the depth cues and the rotate
// toggle, so the WebAssembly views are compared with the Canvas 2D view.
// web/wasm/README.md and web/src/views/box3d.ts describe them. The last test holds the
// WebAssembly points view's draw by the library piece points@1 to its initial payload draw.

import { test, type Page } from '@playwright/test';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { CAMERA } from '../src/views/camera.js';
import { PALETTE } from '../src/render/colormap.js';
import { bodyPixels, drawn, expect, serve, shotPath, WEB } from './util.js';
import { HAVE_PYTHON, startProducer, WASM, type Producer } from './producer.js';

test.skip(!HAVE_PYTHON, 'needs a Python with numpy and websockets (CALIPER_PYTHON)');

const HAVE_WASM = ['caliper-views-loader.js', 'caliper-views.js', 'caliper-views.wasm'].every((f) => fs.existsSync(path.join(WASM, f)));
type El = HTMLElement & { debugState(): Record<string, unknown> };
type Renderer = 'ts' | 'wasm';

/** The renderers this project can show: the Canvas 2D view always, the WebAssembly views with an adapter. */
function renderers(project: string): Renderer[] {
  return project === 'canvas2d' || !HAVE_WASM ? ['ts'] : ['ts', 'wasm'];
}

/** A producer of the scene that also serves test/points3d.html beside the web package's build. */
async function producer(args: string[]): Promise<Producer & { dir: string }> {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'caliper-points3d-'));
  for (const f of fs.readdirSync(path.join(WEB, 'dist'))) fs.copyFileSync(path.join(WEB, 'dist', f), path.join(dir, f));
  fs.copyFileSync(path.join(WEB, 'test', 'points3d.html'), path.join(dir, 'points3d.html'));
  const p = await startProducer(['--dist', dir, '--step-ms', '100000', ...args]);
  return { ...p, dir, stop: () => { p.stop(); fs.rmSync(dir, { recursive: true, force: true }); } };
}

/** The page with one element per renderer, waited on until each has drawn its box (or, in 2-D, its data). */
async function open(page: Page, prod: Producer, which: Renderer[], dims = 3): Promise<void> {
  const u = new URL(prod.url);
  await page.setViewportSize({ width: 1200, height: 960 });
  await page.goto(`${u.origin}/points3d.html?token=${u.searchParams.get('token')}&r=${which.join(',')}`);
  await page.waitForFunction(([ids, dims]) => (ids as string[]).every((id) => {
    const s = (document.getElementById(id) as El | null)?.debugState();
    return !!s && s.status === 'connected' && !!s.renderer && (id !== 'wasm' || s.wasmReady) &&
      s.dims === dims && (dims === 2 || String(s.box ?? '').includes('x='));
  }), [which, dims] as const, { timeout: 30_000 }); // hang guard
  await drawn(page);
}

const state = (page: Page, id: string) => page.evaluate((i) => (document.getElementById(i) as El).debugState(), id);

test('the 3-D view has a box with ticks on x, y and z and the default three-quarter camera, the same in both renderers', async ({ page }, info) => {
  const prod = await producer(['--scene', 'clusters']);
  try {
    const which = renderers(info.project.name);
    await open(page, prod, which);
    const got = await Promise.all(which.map((r) => state(page, r)));
    for (const [k, s] of got.entries()) {
      const cam = s.camera as { az: number; el: number; dist: number };
      // Both TS (float64 CAMERA) and WASM (double kDefaultAzimuth/kDefaultElevation formatted %.9g) report exact values.
      expect(cam.az, which[k]).toBe(CAMERA.AZ);
      expect(cam.el, which[k]).toBe(CAMERA.EL);
      expect(String(s.box), which[k]).toMatch(/^x=[^;]+;y=[^;]+;z=[^;]+$/);
      expect(s.rotate).toBe(false);
    }
    if (got.length === 2) {
      // The same fit and the same labels: the renderers agree within float32/float64 fit math and %.9g formatting.
      const [a, b] = got.map((s) => s.camera as { dist: number });
      expect(Math.abs(b.dist - a.dist)).toBeLessThanOrEqual(8 * 2 ** -23 * a.dist);
      expect(got[1].box).toBe(got[0].box);
    }
    for (const r of which) await page.locator(`#${r}`).screenshot({ path: shotPath(info, `points3d-box-${r}`) });
  } finally {
    prod.stop();
  }
});

/** Counts pixels within tol per RGB channel of want (tol = 0 for exact match, 1 for rgba8unorm rounding). */
function countRgb(px: { data: Uint8Array }, want: readonly number[], tol = 0): number {
  let n = 0;
  for (let i = 0; i < px.data.length; i += 4) {
    if (
      Math.abs(px.data[i] - want[0]) <= tol &&
      Math.abs(px.data[i + 1] - want[1]) <= tol &&
      Math.abs(px.data[i + 2] - want[2]) <= tol
    ) n++;
  }
  return n;
}

test('a point in front of the target is drawn larger than one behind it, which is dimmer with its hue kept', async ({ page }, info) => {
  // Anchors at the box's corners (green), one point in front of the centre (orange), one behind it (red).
  const prod = await producer(['--scene', 'depth']);
  try {
    const which = renderers(info.project.name);
    await open(page, prod, which);
    // Depth-cue dimming (web/src/views/points.ts, points@1 draw.wgsl):
    // Bbox is [-1, 1]^3 (radius sqrt(3)) and the far point sits at (-0.45, -0.45, -0.45).
    // Along the default camera direction e, w_far - fadeW0 = -dot(p_far, e), and
    // fade = 1 - 0.5 * (w_far - fadeW0) / radius. Both TS (1/32 sprite step) and WGSL
    // round PALETTE[3] * fade to the same RGB triple, within +-1 rgba8unorm rounding.
    const ce = Math.cos(CAMERA.EL), se = Math.sin(CAMERA.EL);
    const ca = Math.cos(CAMERA.AZ), sa = Math.sin(CAMERA.AZ);
    const farDepth = 0.45 * (ce * ca + se + ce * sa);
    const farFade = 1 - 0.5 * (farDepth / Math.sqrt(3));
    const wantFar = PALETTE[3].map((v) => Math.round(v * farFade));
    for (const r of which) {
      const { px } = await bodyPixels(page, `#${r}`);
      const nearExact = countRgb(px, PALETTE[1], 0);
      const farExact = countRgb(px, PALETTE[3], 0);
      const farDimmed = countRgb(px, wantFar, 1);
      console.log(`${info.project.name} ${r}: near ${nearExact} px exact; far ${farExact} exact, ${farDimmed} at dimmed ${wantFar.join(',')}`);
      // Structural counts (> 0 and near > far): Canvas2D arc discs and WebGPU square quads rasterise different pixel areas.
      expect(nearExact, r).toBeGreaterThan(0);
      expect(farExact, r).toBe(0);
      expect(farDimmed, r).toBeGreaterThan(0);
      expect(nearExact, r).toBeGreaterThan(farDimmed);
      await page.locator(`#${r}`).screenshot({ path: shotPath(info, `points3d-cues-${r}`) });
    }
  } finally {
    prod.stop();
  }
});


test('the rotate toggle turns the 3-D view until a drag stops it', async ({ page }, info) => {
  const prod = await producer(['--scene', 'clusters']);
  try {
    const which = renderers(info.project.name);
    await open(page, prod, which);
    const az = async (r: string) => ((await state(page, r)).camera as { az: number }).az;
    for (const r of which) {
      const button = page.locator(`#${r}`).locator('button.tool', { hasText: 'rotate' });
      await expect(button).toHaveAttribute('aria-pressed', 'false');
      const az0 = await az(r);
      const before = await bodyPixels(page, `#${r}`);
      await button.click();
      await expect(button).toHaveAttribute('aria-pressed', 'true');
      // It turns: the state says so and the azimuth grows, frame by frame.
      await expect.poll(async () => (await state(page, r)).rotate, { timeout: 30_000, message: `${r}: rotate` }).toBe(true); // hang guard
      await expect.poll(() => az(r), { timeout: 30_000, message: `${r}: azimuth while turning` }).toBeGreaterThan(az0 + 1e-3); // hang guard
      // The TypeScript view applies input at once and turns on every frame; the
      // module draws two more frames.
      if (r === 'wasm') await drawn(page, '#wasm', 2);
      const after = await bodyPixels(page, `#${r}`);
      expect(Buffer.compare(Buffer.from(before.px.data), Buffer.from(after.px.data)), r).not.toBe(0);
      // A drag stops it, and the header shows that.
      const box = (await page.locator(`#${r}`).locator('.body').boundingBox())!;
      await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
      await page.mouse.down();
      await page.mouse.move(box.x + box.width / 2 + 40, box.y + box.height / 2, { steps: 4 });
      await page.mouse.up();
      await expect(button).toHaveAttribute('aria-pressed', 'false');
      await expect.poll(async () => (await state(page, r)).rotate, { timeout: 30_000, message: `${r}: rotate after the drag` }).toBe(false); // hang guard
      // Once the drag's own turn has been drawn, the azimuth stays, however
      // many frames follow: the TypeScript view has no frame pending (it would
      // while turning), and the module draws five more.
      await drawn(page, `#${r}`, 3);
      const az1 = await az(r);
      await drawn(page, `#${r}`, 5);
      expect(await az(r), r).toBe(az1);
    }
  } finally {
    prod.stop();
  }
});

test('a 2-D points view has no rotate toggle and no box', async ({ page }, info) => {
  const flat = await producer(['--dims', '2']);
  try {
    const which = renderers(info.project.name);
    await open(page, flat, which, 2);
    for (const r of which) {
      await expect(page.locator(`#${r}`).locator('button.tool', { hasText: 'rotate' })).toHaveCount(0);
      expect((await state(page, r)).box ?? '', r).toBe('');
    }
  } finally {
    flat.stop();
  }
});

// The WebAssembly points view draws its points with the library piece points@1 on WebGPU, as the
// app does. The module draws four cases both ways (web/wasm/src/points_parity.cpp): a 2-D lattice
// of class labels with labels outside 0 to 255 and NaN, 3-D values through viridis with NaN values
// and the depth cues, a 3-D selection over the dimmed rest, and 20,000 flat 2-D points. It holds the
// piece's picture to the native match tests' tolerances: a pixel whose 3 x 3 neighbourhood in the
// initial payload picture holds one colour has that colour, and any other pixel lies within 1 level of a
// initial payload colour of its neighbourhood. Every case must be drawn by points@1, with none outside.
test('the WebAssembly points view draws with points@1 as with its initial payload draw, within the match tolerances', async ({ page }, info) => {
  test.skip(info.project.name === 'canvas2d' || !HAVE_WASM, 'the WebAssembly views need a WebGPU adapter');
  const files = ['caliper-views-loader.js', 'caliper-views.js', 'caliper-views.wasm'];
  const site = await serve(WEB, (name) => (files.includes(name.slice(1)) ? path.join(WASM, name.slice(1)) : null));
  try {
    await page.goto(`${site.origin}/test/blank.html`);
    const report = await page.evaluate(async ({ base }) => {
      type M = { caliperStats?: Record<string, string>; _caliper_views_points_parity(): number; _caliper_views_destroy(): void };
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
        for (let i = 0; i < 2400 && !f(); i++) await new Promise((ok) => requestAnimationFrame(() => ok(null)));
        return f();
      };
      if (!(await until(() => Number(m.caliperStats?.gfxReady) === 1))) return `fail no layer: ${JSON.stringify(m.caliperStats ?? {})}`;
      if (m._caliper_views_points_parity()) await until(() => !!m.caliperStats?.pointsParity);
      const out = m.caliperStats?.pointsParity ?? 'fail no report';
      m._caliper_views_destroy();
      canvas.remove();
      return out;
    }, { base: `${site.origin}/` });
    console.log(`[${info.project.name}] ${report}`);
    expect(report).toMatch(/^ok /);
    for (const name of ['2d-classes', '3d-values-cues', '3d-selection', '2d-flat-20000'])
      expect(report, name).toMatch(new RegExp(`${name} pieces=1 differing=\\d+ lit=\\d+ largest=\\d+ failed=0`));
  } finally {
    site.close();
  }
});
