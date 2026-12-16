import { test, expect } from '@playwright/test';
import fs from 'node:fs';
import path from 'node:path';
import { f32, mockApp, openBlueprint, ready, VIEWS_FILES, type MockApp } from './blueprint-mock.js';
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
                state.set("region", {#(region.points or {}), region.active and 1 or 0})
                local expected: {boolean} = {false, false, false}
                ${reference}
                state.set("expected", expected)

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
                state.set(probe_view, coordinates)
                scene.finish()
            end
        end)
        local pending_clear = false
        ui.area("count_area", 0.63, 0.74, 0.37, 0.26, {}, function()
            local count, version = picks.count("manifold")
            pending_clear = empty_region and count > 0
            local mask, mask_version = picks.mask("manifold")
            assert(mask == nil or mask_version == version)

            local copy: {number} = {version}
            for _, key in ipairs({0, 5050, 9999}) do
                table.insert(copy, picks.is_selected(key, "manifold") and 1 or 0)
            end
            state.set("copy", copy)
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
  // The next draw can expose only Stop. Read the scene from the ready frame.
  const scene = await page.waitForFunction(() => {
    const bp = (window as any).caliperBlueprint;
    const ui = bp?.debugState()?.uiPieces?.gpu_marks?.stats;
    if (ui?.state !== 'ready' || ui.sceneViewsDrawn !== 2 || ui.message !== '') return null;
    const c = bp.uiPieces.canvasOf('gpu_marks') as HTMLCanvasElement;
    const b = c.getBoundingClientRect();
    const widget = ui.widgets.find((w: any) => w.kind === 'scene');
    return { x: b.left + widget.rect[0], y: b.top + widget.rect[1], w: widget.rect[2], h: widget.rect[3] };
  }, null, { timeout: 90_000 });
  const rect = (await scene.jsonValue())!;
  await scene.dispose();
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
        // Sternbild accent is #B38B59. These channel gaps separate it from series blue
        // and the neutral background, including the antialiased outline.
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
  const waitForCopy = async (selectedCount: number) => {
    await expect.poll(() => page.evaluate(expectedCount => {
      const ui = (window as any).caliperBlueprint.debugState().uiPieces.gpu_marks.stats;
      const mask = ui.pickMasks?.manifold;
      const state = ui.stateValues;
      return mask && mask.count === expectedCount && mask.version === mask.snapshotVersion &&
        state.copy?.[0] >= mask.selectionVersion &&
        state.expected.every((selected: boolean, i: number) => selected === (state.copy?.[i + 1] === 1));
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
      finalMask: w.caliperBlueprint.debugState().uiPieces.gpu_marks.stats.pickMasks.manifold,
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
  expect(errors).toEqual([]);
});
