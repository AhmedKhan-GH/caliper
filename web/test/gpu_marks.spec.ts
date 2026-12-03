import { test, expect } from '@playwright/test';
import fs from 'node:fs';
import path from 'node:path';
import { f32, mockApp, openBlueprint, ready, VIEWS_FILES, type MockApp } from './blueprint-mock.js';
import { REPO } from './util.js';

const PICK_VERSION_CONVERGENCE_FRAMES_MAX = 7;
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
  const probeKeys = [0, 5050, 9999];
  let source = fs.readFileSync(path.join(REPO, 'tests/gallery/gpu_mark_selection/pieces/gpu_lasso/1/ui.luau'), 'utf8');
  for (const view of ['front', 'side'])
    source = source.replace(`if scene.begin("${view}"`, `local probe_view = "${view}"\n            if scene.begin("${view}"`);
  const reference = probeKeys.map((key, i) => `
                do
                    local x, y = scene.world_to_pixels(${points[key * 3]}, ${points[key * 3 + 1]}, ${points[key * 3 + 2]})
                    local hit = false
                    local poly = region.points or {}
                    if #poly >= 3 then
                        local a = poly[#poly]
                        for _, b in ipairs(poly) do
                            if (a[2] > y) ~= (b[2] > y) and x < (b[1] - a[1]) * (y - a[2]) / (b[2] - a[2]) + a[1] then
                                hit = not hit
                            end
                            a = b
                        end
                    end
                    expected[${i + 1}] = hit
                end`).join('');
  source = source.replace('canvas.lasso("select_cloud", {key_space = "manifold"})', `
                local _, region = canvas.lasso("select_cloud", {key_space = "manifold", draw = false})
                state.set("region", {#(region.points or {}), region.active and 1 or 0})
                local expected: {boolean} = {false, false, false}
                ${reference}
                state.set("expected", expected)`);
  // Visible probes share the cloud keys but do not participate in region selection.
  source = source.replaceAll('scene.finish()', `
                scene.points("probes", {xs = {0.45, 0.65, 0.85}, ys = {0.55, 0.55, 0.55}, zs = {1, 1, 1},
                    keys = {0, 5050, 9999}, key_space = "manifold", selectable = false,
                    color = theme.series_color(1), size = 14})
                local coordinates: {number} = {}
                for i = 0, 2 do
                    local x, y = scene.world_to_pixels(0.45 + i * 0.2, 0.55, 1)
                    local r = scene.rect()
                    table.insert(coordinates, r.x + x)
                    table.insert(coordinates, r.y + y)
                end
                state.set(probe_view, coordinates)
                scene.finish()`);
  source = source.replace('ui.text("Selection Readout")', `
            local copy: {number} = {version}
            for _, key in ipairs({0, 5050, 9999}) do
                table.insert(copy, picks.is_selected(key, "manifold") and 1 or 0)
            end
            state.set("copy", copy)
            ui.text("Selection Readout")`);
  const id = 'gpu_marks';
  const blueprint = { caliper_blueprint: 4, instrument: { title: 'GPU Mark Selection' },
    panel: [{ id, primitive: 'ui', title: 'Million Point Selection' }], layout: id };
  const panel = ready(id, 'ui', { series: {}, tensors: {}, tables: {},
    raw_sources: { manifold: { ...f32(points, [count, 3]), source: 'manifold' } }, states: { reference_count: 0 }, step: 0,
    ui_piece: { id: 'gpu_marks_ui', piece: { name: 'gpu_lasso', version: 1, from: 'inline', hash: `sha256:${'a'.repeat(64)}` },
      state: 'ready', error: null, frame_ms: 16, source, params: {}, resources: {}, selections: {} } });
  const app: MockApp = { blueprints: { [id]: blueprint }, data: { [id]: { [id]: panel } }, requests: [] };
  const errors: string[] = [];
  page.on('pageerror', error => errors.push(error.message));
  // Capture in the render task before WebGPU expires its surface texture.
  await page.addInitScript(() => {
    const original = window.requestAnimationFrame.bind(window);
    window.requestAnimationFrame = callback => original(time => {
      callback(time);
      (window as any).gpuMarkSample?.();
    });
  });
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
  // Pair every rendered frame with its CPU expectations from the gesture vertices.
  await page.evaluate(() => {
    const w = window as any;
    w.gpuMarkFrames = [];
    w.gpuMarkRecord = true;
    const probe = document.createElement('canvas');
    const g = probe.getContext('2d', { willReadFrequently: true })!;
    let previousFrame = w.caliperBlueprint.debugState().uiPieces.gpu_marks.stats.frames;
    w.gpuMarkSample = () => {
      if (!w.gpuMarkRecord) return;
      const bp = w.caliperBlueprint;
      const c = bp.uiPieces.canvasOf('gpu_marks') as HTMLCanvasElement;
      const ui = bp.debugState().uiPieces.gpu_marks.stats;
      const mask = ui.pickMasks?.manifold;
      if (mask && c.width && c.height && ui.frames > previousFrame) {
        previousFrame = ui.frames;
        probe.width = c.width; probe.height = c.height;
        g.drawImage(c, 0, 0);
        const px = g.getImageData(0, 0, c.width, c.height).data;
        const goldAt = (x: number, y: number) => {
          const at = 4 * (Math.round(y) * c.width + Math.round(x));
          return px[at] > px[at + 1] + 10 && px[at + 1] > px[at + 2] + 20;
        };
        const state = ui.stateValues;
        const gpu = ['front', 'side'].map(view => [0, 1, 2].map(i => goldAt(state[view][2 * i], state[view][2 * i + 1])));
        const cpu = [false, false];
        // Both CPU views precede the scenes. Their highlights must match the published copy.
        for (let y = Math.ceil(c.height * 0.81); y < c.height - 10; ++y)
          for (let x = 8; x < c.width * 0.60; ++x)
            if (goldAt(x, y)) cpu[x < c.width * 0.25 ? 0 : 1] = true;
        w.gpuMarkFrames.push({ frame: ui.frames, ...mask, gpu, cpu, surfaceAlpha: px[3],
          expected: state.expected ?? [false, false, false],
          copy: [1, 2, 3].map(i => state.copy?.[i] === 1), copyVersion: state.copy?.[0],
          points: state.region?.[0], active: state.region?.[1] === 1 });
      }
    };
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
  // Clear the selection and hold the empty state, then cancel a replacement lasso.
  await page.mouse.down();
  await page.mouse.up();
  await expect.poll(() => page.evaluate(() => {
    const ui = (window as any).caliperBlueprint.debugState().uiPieces.gpu_marks.stats;
    return ui.pickMasks.manifold.count === 0 && ui.pickMasks.manifold.version === ui.pickMasks.manifold.snapshotVersion;
  })).toBe(true);
  await page.mouse.down();
  for (const [x, y] of polygon.slice(1, 3)) {
    await page.mouse.move(rect.x + x * rect.w, rect.y + y * rect.h);
    await page.evaluate(() => new Promise<void>(done => requestAnimationFrame(() => done())));
  }
  await page.keyboard.press('Escape');
  await page.mouse.up();
  await expect.poll(() => page.evaluate(() => {
    const mask = (window as any).caliperBlueprint.debugState().uiPieces.gpu_marks.stats.pickMasks.manifold;
    return mask.count === 0 && mask.version === mask.snapshotVersion;
  })).toBe(true);
  const { frames, finalMask } = await page.evaluate(() => {
    const w = window as any;
    w.gpuMarkRecord = false;
    return {
      frames: w.gpuMarkFrames as { frame: number; version: number; snapshotVersion: number; count: number;
        convergenceFrames: number; selectionVersion: number; gpu: boolean[][]; cpu: boolean[];
        expected: boolean[]; copy: boolean[]; copyVersion: number; points: number; active: boolean; surfaceAlpha: number }[],
      finalMask: w.caliperBlueprint.debugState().uiPieces.gpu_marks.stats.pickMasks.manifold,
    };
  });
  expect(frames.length).toBeGreaterThan(5);
  expect(frames.some(f => f.expected.every(Boolean))).toBe(true);
  expect(frames.some(f => f.points >= 3 && f.expected.some(Boolean) && !f.expected.every(Boolean))).toBe(true);
  expect(frames.some(f => !f.expected.some(Boolean))).toBe(true);
  let expectedSince = frames[0].frame;
  let prior = '';
  let previousFrame = frames[0].frame;
  let converged = false;
  let maxCopyDelay = 0;
  let selectionSince = frames[0].frame;
  let selectionVersion = frames[0].selectionVersion;
  let versionConverged = false;
  let maxVersionDelay = 0;
  for (const f of frames) {
    expect(f.surfaceAlpha, `Missing WebGPU surface at gesture frame ${f.frame}`).toBe(255);
    expect(f.frame - previousFrame, `Missing gesture frame before ${f.frame}`).toBeLessThanOrEqual(1);
    previousFrame = f.frame;
    for (const [view, actual] of f.gpu.entries())
      expect(actual, `GPU view ${view}, gesture frame ${f.frame}, vertices ${f.points}`).toEqual(f.expected);
    for (const [view, actual] of f.cpu.entries())
      expect(actual, `CPU view ${view}, frame ${f.frame}, copy ${f.copyVersion}`).toBe(f.copy[1]);
    const key = JSON.stringify(f.expected);
    if (key !== prior) { expectedSince = f.frame; prior = key; converged = false; }
    const delay = f.frame - expectedSince;
    if (JSON.stringify(f.copy) !== key) {
      expect.soft(delay, `Stale CPU copy at frame ${f.frame}`).toBeLessThan(PICK_VERSION_CONVERGENCE_FRAMES_MAX);
    } else if (!converged) {
      converged = true;
      maxCopyDelay = Math.max(maxCopyDelay, delay);
      expect.soft(delay, `CPU convergence at frame ${f.frame}`).toBeLessThanOrEqual(PICK_VERSION_CONVERGENCE_FRAMES_MAX);
    }
    if (f.selectionVersion !== selectionVersion) {
      selectionSince = f.frame;
      selectionVersion = f.selectionVersion;
      versionConverged = false;
    }
    const versionDelay = f.frame - selectionSince;
    if (f.copyVersion < selectionVersion) {
      expect.soft(versionDelay, `Stale selection version at frame ${f.frame}`).toBeLessThan(PICK_VERSION_CONVERGENCE_FRAMES_MAX);
    } else if (!versionConverged) {
      versionConverged = true;
      maxVersionDelay = Math.max(maxVersionDelay, versionDelay);
      expect.soft(versionDelay, `Selection version convergence at frame ${f.frame}`).toBeLessThanOrEqual(PICK_VERSION_CONVERGENCE_FRAMES_MAX);
    }
    if (!f.active && f.version === f.snapshotVersion && f.points < 3) expect(f.count).toBe(0);
  }
  expect(finalMask.version).toBe(finalMask.snapshotVersion);
  expect(finalMask.convergenceFrames).toBeLessThanOrEqual(PICK_VERSION_CONVERGENCE_FRAMES_MAX);
  console.log(`GPU mask browser convergence: ${finalMask.convergenceFrames} frames; CPU highlight delay=${maxCopyDelay}; selection version delay=${maxVersionDelay}; rows=${count}; samples=${frames.length}`);
  expect(errors).toEqual([]);
});
