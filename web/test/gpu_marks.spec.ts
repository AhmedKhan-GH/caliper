import { test, expect } from '@playwright/test';
import fs from 'node:fs';
import path from 'node:path';
import { f32, mockApp, openBlueprint, panelData, PAGE_CANVAS, snapshot, tensorSlot, VIEWS_FILES, type MockApp } from './blueprint-mock.js';
import { attachUiPiece, bindUiFixtureSlots, stateDeclarations } from './ui-snapshot.js';
import { REPO } from './util.js';

const WASM = process.env.CALIPER_WASM_DIR ?? path.join(REPO, 'python', 'caliper', '_web');
test('GPU lasso updates both views and its versioned browser copy converges @nightly', async ({ page }, info) => {
  test.skip(info.project.name === 'canvas2d', 'GPU selection needs WebGPU');
  test.skip(!VIEWS_FILES.every(f => fs.existsSync(path.join(WASM, f))), 'needs the WebAssembly build');
  test.setTimeout(180_000);
  // SwiftShader input can delay the final copy poll.
  test.slow(info.project.name === 'swiftshader');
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
  // This inline piece is the public input under test. It does not read another fixture.
  const source = `--!strict
return {
    draw = function(_ctx: UiContext): ()
        ui.area("cpu_area", 0.0, 0.74, 0.24, 0.26, {}, function()
            ui.text("Canvas Key 5050")
            local w, h = ui.avail_size()
            canvas.begin("cpu_mark", w, h)
            canvas.rect_filled(12, 12, w - 24, h - 24, theme.series_color(1))
            canvas.mark(12, 12, w - 24, h - 24, {key = 5050, key_space = "manifold"})
            canvas.finish()
        end)
        ui.area("cpu_plot_area", 0.26, 0.74, 0.34, 0.26, {}, function()
            ui.text("Plot Key 5050")
            local w, h = ui.avail_size()
            if plot.begin("cpu_plot", {width = w, height = h, x_min = -1, x_max = 1,
                y_min = -1, y_max = 1, legend = false}) then
                plot.scatter("center", {0}, {0}, {keys = {5050}, key_space = "manifold",
                    color = theme.series_color(1), marker_size = 5})
                plot.finish()
            end
        end)
        local empty_region = false
        ui.area("front_area", 0.0, 0.0, 0.5, 0.71, {}, function()
            local w, h = ui.avail_size()
            local probe_view = "front"
            if scene.begin("front", w, h, {
                camera = "orbit", azimuth = 0, elevation = 0, distance = 3.2,
                target = {0, 0, 0}, lock_view = true, axes = false, labels = false,
            }) then
                scene.points("cloud", {source = "manifold", x = 1, y = 2, z = 3,
                    color = theme.series_color(1), size = 2})

                local _, region = canvas.lasso("select_cloud", {key_space = "manifold", draw = false})
                empty_region = #(region.points or {}) < 3
                state.set("region_points", #(region.points or {}))
                state.set("region_active", region.active == true)
                local expected: {boolean} = {false, false, false}
                ${reference}
                for i = 1, 3 do state.set("expected_" .. tostring(i), expected[i]) end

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
                state.set(probe_view, string.format("%.5f,%.5f,%.5f,%.5f,%.5f,%.5f",
                    coordinates[1], coordinates[2], coordinates[3], coordinates[4], coordinates[5], coordinates[6]))
                scene.finish()
            end
        end)
        ui.area("side_area", 0.5, 0.0, 0.5, 0.71, {}, function()
            local w, h = ui.avail_size()
            local probe_view = "side"
            if scene.begin("side", w, h, {
                camera = "orbit", azimuth = 48, elevation = 24, distance = 3.2,
                target = {0, 0, 0}, lock_view = true, axes = false, labels = false,
            }) then
                scene.points("cloud", {source = "manifold", x = 1, y = 2, z = 3,
                    color = theme.series_color(1), size = 2})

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
                state.set(probe_view, string.format("%.5f,%.5f,%.5f,%.5f,%.5f,%.5f",
                    coordinates[1], coordinates[2], coordinates[3], coordinates[4], coordinates[5], coordinates[6]))
                scene.finish()
            end
        end)
        local pending_clear = false
        ui.area("count_area", 0.63, 0.74, 0.37, 0.26, {}, function()
            local count, version = picks.count("manifold")
            pending_clear = empty_region and count > 0
            local mask, mask_version = picks.mask("manifold")
            assert(mask == nil or mask_version == version)

            state.set("copy_version", version)
            for i, key in ipairs({0, 5050, 9999}) do
                state.set("copy_" .. tostring(i), picks.is_selected(key, "manifold"))
            end
            ui.text("Selection Readout")
            ui.text(string.format("Selected: %d", count))
            ui.text(string.format("CPU reference: %d", state.get("reference_count") or 0))
            ui.text(string.format("Version: %d", version))
        end)
        -- Let a clear finish on the GPU after the script reads the previous copy.
        -- Only the outer draw can pause between this read and the final flush.
        if pending_clear then
            local total = 0
            for i = 1, 500000 do total += i end
            assert(total > 0)
        end
    end,
}`;
  const id = 'gpu_marks';
  const states = { reference_count: 0, front: '', side: '', region_points: 0, region_active: false,
    copy_version: 0, copy_1: false, copy_2: false, copy_3: false, expected_1: false, expected_2: false, expected_3: false };
  const blueprint = { caliper_blueprint: 4, instrument: { title: 'GPU Mark Selection' },
    panel: [{ id, primitive: 'ui', title: 'Million Point Selection' }], layout: id,
    state: stateDeclarations(states) };
  bindUiFixtureSlots(blueprint, id, ['manifold']);
  attachUiPiece(blueprint, id, source, { program: 'gpu_marks_ui', name: 'gpu_lasso', frameMs: 16 });
  const panel = panelData(id, 'ui', [tensorSlot('manifold', 'manifold', f32(points, [count, 3]))]);
  const full = snapshot(id, blueprint, { frame: { panels: [panel], states } });
  const unchanged = snapshot(id, blueprint, { blueprint: undefined, frame: undefined });
  const app: MockApp = { snapshots: { [id]: (args) =>
    args.known_frame === full.result.frame_version && args.known_blueprint === full.result.blueprint_version ? unchanged : full,
  }, requests: [] };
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
  // A frame that waits for GPU uploads can count scenes before it publishes their input rectangles.
  const scene = await page.waitForFunction((selector) => {
    const facts = (window as any).caliperBlueprint?.debugState().page;
    const ui = facts?.uiPieces?.gpu_marks;
    if (ui?.state !== 'ready' || !ui.published || ui.sceneViewsDrawn !== 2) return null;
    const front = ui.widgets.find((w: any) => w.kind === 'scene' && w.label === 'front');
    const canvas = document.querySelector<HTMLCanvasElement>(selector);
    if (!front || !canvas) return null;
    const box = canvas.getBoundingClientRect();
    const [x, y, w, h] = front.rect;
    return { x: box.left + x, y: box.top + y, w, h };
  }, PAGE_CANVAS, { timeout: 90_000 });
  const rect = (await scene.jsonValue())!;
  await scene.dispose();
  // Pair every rendered frame with its CPU expectations from the gesture vertices.
  await page.evaluate((selector) => {
    const w = window as any;
    w.gpuMarkFrames = [];
    w.gpuMarkRecord = true;
    const probe = document.createElement('canvas');
    const g = probe.getContext('2d', { willReadFrequently: true })!;
    let previousFrame = w.caliperBlueprint.debugState().page.uiPieces.gpu_marks.frames;
    w.gpuMarkSample = () => {
      if (!w.gpuMarkRecord) return;
      const c = document.querySelector<HTMLCanvasElement>(selector)!;
      const facts = w.caliperBlueprint.debugState().page;
      const ui = facts.uiPieces.gpu_marks;
      const mask = ui.pickMasks?.manifold;
      const content = facts.panels.gpu_marks.contentRect;
      const state = facts.states;
      if (mask && content && c.width && c.height && ui.frames > previousFrame && state.front && state.side) {
        previousFrame = ui.frames;
        probe.width = c.width; probe.height = c.height;
        g.drawImage(c, 0, 0);
        const px = g.getImageData(0, 0, c.width, c.height).data;
        // Sternbild accent is #B38B59. These channel gaps separate it from series blue
        // and the neutral background, including the antialiased outline.
        const box = c.getBoundingClientRect();
        const sx = c.width / box.width, sy = c.height / box.height;
        const goldAt = (x: number, y: number) => {
          const at = 4 * (Math.round(y * sy) * c.width + Math.round(x * sx));
          return px[at] > px[at + 1] + 10 && px[at + 1] > px[at + 2] + 20;
        };
        const gpu = [state.front, state.side].map((encoded: string) => {
          const coordinates = encoded.split(',').map(Number);
          return [0, 1, 2].map(i => goldAt(coordinates[2 * i], coordinates[2 * i + 1]));
        });
        const cpu = [false, false];
        // Both CPU views precede the scenes. Their highlights must match the published copy.
        for (let y = Math.ceil(content.h * 0.81); y < content.h - 10; ++y)
          for (let x = 8; x < content.w * 0.60; ++x)
            if (goldAt(content.x + x, content.y + y)) cpu[x < content.w * 0.25 ? 0 : 1] = true;
        const surface = 4 * (Math.round(content.y * sy) * c.width + Math.round(content.x * sx));
        w.gpuMarkFrames.push({ frame: ui.frames, ...mask, gpu, cpu, surfaceAlpha: px[surface + 3],
          expected: [state.expected_1, state.expected_2, state.expected_3],
          copy: [state.copy_1, state.copy_2, state.copy_3], copyVersion: state.copy_version,
          points: state.region_points, active: state.region_active });
      }
    };
  }, PAGE_CANVAS);
  const polygon = [[0.04, 0.04], [0.96, 0.04], [0.96, 0.96], [0.04, 0.96], [0.04, 0.04]];
  await page.mouse.move(rect.x + polygon[0][0] * rect.w, rect.y + polygon[0][1] * rect.h);
  await page.mouse.down();
  for (const [x, y] of polygon.slice(1)) {
    await page.mouse.move(rect.x + x * rect.w, rect.y + y * rect.h);
    await page.evaluate(() => new Promise<void>(done => requestAnimationFrame(() => done())));
  }
  await page.mouse.up();
  const waitForCopy = async (selectedCount: number) => {
    await expect.poll(() => page.evaluate(expectedCount => {
      const facts = (window as any).caliperBlueprint.debugState().page;
      const mask = facts.uiPieces.gpu_marks.pickMasks?.manifold;
      const { states: state } = facts;
      return mask && mask.count === expectedCount && mask.version === mask.snapshotVersion &&
        state.copy_version >= mask.selectionVersion &&
        [state.expected_1, state.expected_2, state.expected_3].every((selected: boolean, i: number) =>
          selected === state[`copy_${i + 1}`]);
    }, selectedCount), { timeout: 60_000 }).toBe(true);
  };
  await waitForCopy(count);
  // Clear the selection and hold the empty state, then cancel a replacement lasso.
  await page.mouse.down();
  await page.mouse.up();
  await waitForCopy(0);
  await page.mouse.down();
  for (const [x, y] of polygon.slice(1, 3)) {
    await page.mouse.move(rect.x + x * rect.w, rect.y + y * rect.h);
    await page.evaluate(() => new Promise<void>(done => requestAnimationFrame(() => done())));
  }
  await page.keyboard.press('Escape');
  await page.mouse.up();
  await waitForCopy(0);
  const { frames, finalMask } = await page.evaluate(() => {
    const w = window as any;
    w.gpuMarkRecord = false;
    return {
      frames: w.gpuMarkFrames as { frame: number; version: number; snapshotVersion: number; count: number;
        convergenceFrames: number; selectionVersion: number; gpu: boolean[][]; cpu: boolean[];
        expected: boolean[]; copy: boolean[]; copyVersion: number; points: number; active: boolean; surfaceAlpha: number }[],
      finalMask: w.caliperBlueprint.debugState().page.uiPieces.gpu_marks.pickMasks.manifold,
    };
  });
  expect(frames.length).toBeGreaterThan(0);
  // A polygon needs three vertices before it can enclose a point.
  expect(frames.some(f => f.expected.every(Boolean))).toBe(true);
  expect(frames.some(f => f.points >= 3 && f.expected.some(Boolean) && !f.expected.every(Boolean))).toBe(true);
  expect(frames.some(f => !f.expected.some(Boolean))).toBe(true);
  // Consecutive frame IDs verify complete capture, independent of elapsed time.
  let previousFrame = frames[0].frame - 1;
  for (const f of frames) {
    // An opaque RGBA8 surface has alpha 255.
    expect(f.surfaceAlpha, `Missing WebGPU surface at gesture frame ${f.frame}`).toBe(255);
    expect(f.frame - previousFrame, `Missing gesture frame before ${f.frame}`).toBe(1);
    previousFrame = f.frame;
    for (const [view, actual] of f.gpu.entries())
      expect(actual, `GPU view ${view}, gesture frame ${f.frame}, vertices ${f.points}`).toEqual(f.expected);
    for (const [view, actual] of f.cpu.entries())
      expect(actual, `CPU view ${view}, frame ${f.frame}, copy ${f.copyVersion}`).toBe(f.copy[1]);
    expect(f.copyVersion, `Script selection at frame ${f.frame}`).toBe(f.snapshotVersion);
    if (!f.active && f.version === f.snapshotVersion && f.points < 3) expect(f.count).toBe(0);
  }
  expect(finalMask.version).toBe(finalMask.snapshotVersion);
  console.log(`GPU mask browser convergence: ${finalMask.convergenceFrames} frames; rows=${count}; samples=${frames.length}`);
  expect(app.requests.every(({ name }) => name === 'page.snapshot' || name.startsWith('GET caliper-views'))).toBe(true);
  expect(errors).toEqual([]);
});
