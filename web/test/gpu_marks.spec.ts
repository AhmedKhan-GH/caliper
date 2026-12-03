import { test, expect } from '@playwright/test';
import fs from 'node:fs';
import path from 'node:path';
import { f32, mockApp, openBlueprint, ready, VIEWS_FILES, type MockApp } from './blueprint-mock.js';
import { REPO } from './util.js';

const PICK_VERSION_CONVERGENCE_FRAMES_MAX = 5;
const WASM = process.env.CALIPER_WASM_DIR ?? path.join(REPO, 'python', 'caliper', '_web');
test('GPU lasso updates both views and its versioned browser copy converges', async ({ page }, info) => {
  test.skip(info.project.name === 'canvas2d', 'GPU selection needs WebGPU');
  test.skip(!VIEWS_FILES.every(f => fs.existsSync(path.join(WASM, f))), 'needs the WebAssembly build');
  test.setTimeout(180_000);
  // SwiftShader checks the same path at 10,000 rows. Hardware WebGPU checks one million.
  const layers = info.project.name === 'swiftshader' ? 1 : 100;
  const count = layers * 10_000;
  const points = new Float32Array(count * 3);
  let row = 0;
  for (let z = 0; z < layers; ++z)
    for (let y = 0; y < 100; ++y)
      for (let x = 0; x < 100; ++x) {
        points[row++] = (x + 0.37) / 60 - 0.83;
        points[row++] = (y + 0.61) / 60 - 0.83;
        points[row++] = (z + 0.23) / 150 - 0.33;
      }
  const source = fs.readFileSync(path.join(REPO, 'tests/gallery/gpu_mark_selection/pieces/gpu_lasso/1/ui.luau'), 'utf8');
  const id = 'gpu_marks';
  const blueprint = { caliper_blueprint: 4, instrument: { title: 'GPU Mark Selection' },
    panel: [{ id, primitive: 'ui', title: 'Million Point Selection' }], layout: id };
  const panel = ready(id, 'ui', { series: {}, tensors: {}, tables: {},
    raw_sources: { manifold: { ...f32(points, [count, 3]), source: 'manifold' } }, states: {}, step: 0,
    ui_piece: { id: 'gpu_marks_ui', piece: { name: 'gpu_lasso', version: 1, from: 'inline', hash: `sha256:${'a'.repeat(64)}` },
      state: 'ready', error: null, frame_ms: 16, source, params: {}, resources: {}, selections: {} } });
  const app: MockApp = { blueprints: { [id]: blueprint }, data: { [id]: { [id]: panel } }, requests: [] };
  const errors: string[] = [];
  page.on('pageerror', error => errors.push(error.message));
  await mockApp(page, app, WASM);
  await page.setViewportSize({ width: 960, height: 650 });
  await openBlueprint(page, id);
  await expect.poll(() => page.evaluate(() => {
    const ui = (window as any).caliperBlueprint?.debugState()?.uiPieces?.gpu_marks?.stats;
    return { state: ui?.state, scenes: ui?.sceneViewsDrawn, message: ui?.message };
  }), { timeout: 90_000 }).toEqual({ state: 'ready', scenes: 2, message: '' });
  const rect = await page.evaluate(() => {
    const bp = (window as any).caliperBlueprint;
    const c = bp.uiPieces.canvasOf('gpu_marks') as HTMLCanvasElement;
    const b = c.getBoundingClientRect();
    const widget = bp.debugState().uiPieces.gpu_marks.stats.widgets.find((w: any) => w.kind === 'scene');
    return { x: b.left + widget.rect[0], y: b.top + widget.rect[1], w: widget.rect[2], h: widget.rect[3] };
  });
  // Keep every presented frame in the page as counters, never as million-row arrays.
  await page.evaluate(() => {
    const w = window as any;
    w.gpuMarkFrames = [];
    w.gpuMarkRecord = true;
    const probe = document.createElement('canvas');
    const g = probe.getContext('2d', { willReadFrequently: true })!;
    function sample() {
      if (!w.gpuMarkRecord) return;
      const bp = w.caliperBlueprint;
      const c = bp.uiPieces.canvasOf('gpu_marks') as HTMLCanvasElement;
      const ui = bp.debugState().uiPieces.gpu_marks.stats;
      const mask = ui.pickMasks?.manifold;
      if (mask && c.width && c.height) {
        probe.width = c.width; probe.height = c.height;
        g.drawImage(c, 0, 0);
        const px = g.getImageData(0, 0, c.width, c.height).data;
        const gold = [0, 0];
        for (const [side, widget] of ui.widgets.filter((x: any) => x.kind === 'scene').entries()) {
          const [x, y, width, height] = widget.rect;
          for (let yy = Math.ceil(y + height * 0.15); yy < y + height * 0.85; yy += 4)
            for (let xx = Math.ceil(x + width * 0.15); xx < x + width * 0.85; xx += 4) {
              const at = 4 * (yy * c.width + xx);
              if (px[at] > px[at + 1] + 10 && px[at + 1] > px[at + 2] + 20) ++gold[side];
            }
        }
        w.gpuMarkFrames.push({ frame: ui.frames, ...mask, gold });
      }
      requestAnimationFrame(sample);
    }
    requestAnimationFrame(sample);
  });
  const polygon = [[0.04, 0.04], [0.96, 0.04], [0.96, 0.96], [0.04, 0.96], [0.04, 0.04]];
  await page.mouse.move(rect.x + polygon[0][0] * rect.w, rect.y + polygon[0][1] * rect.h);
  await page.mouse.down();
  for (const [x, y] of polygon.slice(1)) {
    await page.mouse.move(rect.x + x * rect.w, rect.y + y * rect.h);
    await page.evaluate(() => new Promise<void>(done => requestAnimationFrame(() => done())));
  }
  await page.mouse.up();
  await expect.poll(() => page.evaluate(count => {
    const mask = (window as any).caliperBlueprint.debugState().uiPieces.gpu_marks.stats.pickMasks?.manifold;
    return mask && mask.count === count && mask.version === mask.snapshotVersion;
  }, count), { timeout: 60_000 }).toBe(true);
  const { frames, finalMask } = await page.evaluate(() => {
    const w = window as any;
    w.gpuMarkRecord = false;
    return {
      frames: w.gpuMarkFrames as { frame: number; version: number; snapshotVersion: number; count: number; convergenceFrames: number; gold: number[] }[],
      finalMask: w.caliperBlueprint.debugState().uiPieces.gpu_marks.stats.pickMasks.manifold,
    };
  });
  expect(frames.some(f => f.gold[0] > 100 && f.gold[1] > 100)).toBe(true);
  for (const f of frames.filter(f => f.gold[0] > 100)) expect(f.gold[1], `frame ${f.frame}`).toBeGreaterThan(100);
  const intermediate = Math.max(...frames.map(f => f.convergenceFrames));
  const bound = finalMask.convergenceFrames;
  expect(finalMask.version).toBe(finalMask.snapshotVersion);
  console.log(`GPU mask browser final convergence: ${bound} frames; intermediate maximum=${intermediate}; rows=${count}; samples=${frames.length}`);
  expect(bound).toBeLessThanOrEqual(PICK_VERSION_CONVERGENCE_FRAMES_MAX);
  expect(errors).toEqual([]);
});
