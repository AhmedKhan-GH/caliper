import fs from 'node:fs';
import path from 'node:path';
import type { Expect } from '../../web/node_modules/@playwright/test/index';
import { appSideMissing, decodePng, recordParityMetrics, REPO, WEB, serve } from '../../web/test/util.js';
import { mockApp, openBlueprint, PAGE_CANVAS, pageState, VIEWS_FILES, type MockApp } from '../../web/test/blueprint-mock.js';
import { ColorStats, pixelDeltaE, sameColor, DELTA_E_JND } from '../../web/test/color.js';

// The rules of web/test/draw_parity.spec.ts, without a bloom: an interior pixel has the same color in
// both pictures under the one color rule of web/test/color.ts (ΔE*ab at most 2.3 and the same alpha)
// and the same ID. An edge pixel over the rule that takes neither side (its color is not the color of
// a pixel of the other picture's 3 by 3 neighborhood) counts in the reported share, not gated.
function compare(size: number, app: Uint8Array, aIds: Uint32Array, web: Uint8Array, wIds: Uint32Array) {
  const sameAround = (ids: Uint32Array, x: number, y: number) => {
    const p = y * size + x;
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      const nx = x + dx, ny = y + dy;
      if (nx < 0 || ny < 0 || nx >= size || ny >= size) continue;
      const q = ny * size + nx;
      if (ids[2 * q] !== ids[2 * p] || ids[2 * q + 1] !== ids[2 * p + 1]) return false;
    }
    return true;
  };
  const tookSide = (a: Uint8Array, b: Uint8Array, x: number, y: number) => {
    const p = 4 * (y * size + x);
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      const nx = x + dx, ny = y + dy;
      if (nx < 0 || ny < 0 || nx >= size || ny >= size) continue;
      if (sameColor(a, p, b, 4 * (ny * size + nx))) return true;
    }
    return false;
  };
  const color = new ColorStats();
  let interior = 0, edge = 0, edgeDiffer = 0, idMismatch = 0;
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const p = y * size + x, o = 4 * p;
    const e = pixelDeltaE(app, o, web, o);
    if (sameAround(aIds, x, y) && sameAround(wIds, x, y)) {
      interior++;
      color.add(app, web, o, x, y, e);
      if (aIds[2 * p] !== wIds[2 * p] || aIds[2 * p + 1] !== wIds[2 * p + 1]) idMismatch++;
    } else {
      edge++;
      const same = e <= DELTA_E_JND && app[o + 3] === web[o + 3];
      if (!same && !tookSide(app, web, x, y) && !tookSide(web, app, x, y)) edgeDiffer++;
    }
  }
  const share = (v: number) => Math.round(v * 1e6) / 1e6;
  return { interior, edge, edgeShare: share(edge / (size * size)), edgeDiffer, differShare: share(edgeDiffer / (size * size)),
    idMismatch, color };
}

export function registerInterpPieceTests(test: typeof import('../../web/node_modules/@playwright/test/index').test, expect: Expect) {
  // Ten seconds is a hang guard for asynchronous browser behavior.
  expect = expect.configure({ timeout: 10_000 });
  for (const variant of ['', 'density', 'density_narrow', 'narrow_cells', 'connected_cells', 'exposure', 'sparse_graph']) test(
    `interpretation pieces preserve native colors and picks in the browser${variant ? ` (${variant})` : ''}`, { tag: '@nightly' }, async ({ page }, info) => {
    test.skip(info.project.name === 'canvas2d', 'Piece draws require WebGPU.');
    const fixture = path.join(process.env.CALIPER_INTERP_PIECES_OUT ?? path.join(REPO, 'cmake-build-release/tests/interp_pieces/out'), variant);
    const wasm = process.env.CALIPER_WASM_DIR ?? path.join(REPO, 'python/caliper/_web');
    const files = ['caliper-views-loader.js', 'caliper-views.js', 'caliper-views.wasm'];
    const hasFixture = fs.existsSync(path.join(fixture, 'frames.bin'));
    const hasViews = files.every((f) => fs.existsSync(path.join(wasm, f)));
    if (!hasFixture) appSideMissing(info, `no native fixture in ${fixture}: caliper_interp_piece_gpu writes it on Metal`);
    if (!hasViews) appSideMissing(info, `needs the WebAssembly views in ${wasm}`);
    test.setTimeout(180_000);
    const plan = JSON.parse(fs.readFileSync(path.join(fixture, 'plan.json'), 'utf8'));
    const picks = JSON.parse(fs.readFileSync(path.join(fixture, 'picks.json'), 'utf8'));
    const frames = fs.readFileSync(path.join(fixture, 'frames.bin')).toString('base64');
    const density = variant !== '' && variant !== 'exposure' && variant !== 'sparse_graph';
    // Derive each dense variant's expected node count and 1-px density-marker IDs from the fixture's
    // graph_dense.viewer.json `nodes` resource (exported by tests/interp_pieces/test_gpu.mm and
    // tests/interp_pieces/dense_cells.h): nodes.count is the total node count (512 for density and
    // density_narrow, 16 for narrow_cells, 93 for connected_cells), and node_vs of
    // src/builder/programs/library/pieces/attribution_graph/1/draw.wgsl:186-199 switches a node to a
    // single-pixel density marker when its screen radius `nodes[i].position.w * (plan.size * 0.5) < 2.0`
    // (position.w is f32 at byte 12 of each 48-byte node record under identity clip; all nodes in
    // density/density_narrow/narrow_cells and nodes 0..90 in connected_cells).
    let rasterCount = 0;
    const densityIds = new Set<number>();
    if (density) {
      const viewer = JSON.parse(fs.readFileSync(path.join(fixture, 'graph_dense.viewer.json'), 'utf8'));
      const nodes = viewer.resources.find((r: { resource: string }) => r.resource === 'nodes');
      expect(nodes, 'graph_dense.viewer.json holds the nodes resource').toBeDefined();
      rasterCount = nodes.count;
      expect(rasterCount, 'the fixture nodes resource is non-empty').toBeGreaterThan(0);
      const nodeBytes = Buffer.from(nodes.bytes);
      for (let i = 0; i < nodes.count; ++i) {
        const radiusPx = nodeBytes.readFloatLE(i * nodes.stride + 12) * (plan.size * 0.5);
        if (radiusPx < 2.0) densityIds.add(i);
      }
      expect(densityIds.size, 'the fixture holds density markers (radius < 2 px)').toBeGreaterThan(0);
    }
    expect(plan.programs.map((p: { id: string }) => p.id).sort()).toEqual(
      density ? ['graph_dense'] : variant === 'exposure' ? ['graph', 'graph_selected', 'graph_selected_weak'] :
        variant === 'sparse_graph' ? ['graph', 'graph_selected'] :
        ['examples_0', 'examples_1', 'graph', 'graph_selected', 'logits', 'recovery']);
    if (density) {
      // Viewport sizes from tests/interp_pieces/test_gpu.mm:305-307 (512, 256, 256) and dense_cells.h:226,251 (512).
      expect(plan.size).toBe(variant === 'density' || variant === 'connected_cells' ? 512 : 256);
      expect(picks.graph_dense).toHaveLength(rasterCount);
      expect(new Set(picks.graph_dense.map(([x, y]: number[]) => `${x},${y}`)).size).toBe(rasterCount);
    }
    page.on('console', (message) => console.log(`browser: ${message.text()}`));
    const site = await serve(WEB, (name) => files.includes(name.slice(1)) ? path.join(wasm, name.slice(1)) : null);
    const metrics: { programs: Record<string, unknown> } = { programs: {} };
    try {
      await page.goto(`${site.origin}/test/blank.html`);
      const result = await page.evaluate(async ({ base, frames, plan }) => {
        const { preloadCaliperViews } = await import(base + 'caliper-views-loader.js');
        const { factory, wasm } = await preloadCaliperViews(base);
        const canvas = document.createElement('canvas');
        document.body.append(canvas);
        const module = await factory({ canvas, caliperConfig: { src: '' },
          instantiateWasm: (imports: WebAssembly.Imports, receive: (i: WebAssembly.Instance, m: WebAssembly.Module) => void) => {
            WebAssembly.instantiate(wasm as WebAssembly.Module, imports).then((i) => receive(i, wasm));
            return {};
          }, print: (s: string) => console.log(s), printErr: (s: string) => console.error(s),
        });
        const until = async (ready: () => boolean) => {
          for (let frame = 0; frame < 6000 && !ready(); frame++)
            await new Promise((resolve) => requestAnimationFrame(resolve));
          if (!ready()) throw new Error('The browser module did not publish completion.');
        };
        const encode = (b: Uint8Array) => {
          let s = '';
          for (let i = 0; i < b.length; i += 0x8000) s += String.fromCharCode(...b.subarray(i, i + 0x8000));
          return btoa(s);
        };
        try {
          await until(() => Number(module.caliperStats?.gfxReady) === 1);
          const bytes = Uint8Array.from(atob(frames), (ch) => ch.charCodeAt(0));
          const p = module._malloc(bytes.length), q = module.stringToNewUTF8(plan);
          module.HEAPU8.set(bytes, p);
          const started = module._caliper_views_draw_parity(p, bytes.length, q);
          module._free(p); module._free(q);
          if (!started) throw new Error('The browser rejected the fixture.');
          await until(() => !!module.caliperStats?.drawParity);
          const drawn: Record<string, { code: string; message: string; color: string; ids: string }> = {};
          for (const [id, raw] of Object.entries(module.caliperDrawParity ?? {})) {
            const r = raw as { code: string; message: string; color: Uint8Array; ids: Uint8Array };
            drawn[id] = { code: r.code, message: r.message, color: encode(r.color), ids: encode(r.ids) };
          }
          return { report: module.caliperStats.drawParity, errors: module.caliperStats.gfxErrors ?? '', drawn };
        } finally { module._caliper_views_destroy(); canvas.remove(); }
      }, { base: `${site.origin}/`, frames, plan: JSON.stringify(plan) });
      expect(result.report).toMatch(/^ok /);
      expect(result.errors).toBe('');
      for (const pp of plan.programs) {
        const r = result.drawn[pp.id];
        expect(r.code, `${pp.id}: ${r.message}`).toBe('');
        const color = Buffer.from(r.color, 'base64'), ids = Buffer.from(r.ids, 'base64');
        expect(color.length).toBe(plan.size * plan.size * 4);
        expect(ids.length).toBe(plan.size * plan.size * 8);
        const app = fs.readFileSync(path.join(fixture, 'app', pp.id + '.color'));
        const appIds = fs.readFileSync(path.join(fixture, 'app', pp.id + '.id'));
        const webIds = new Uint32Array(ids.buffer, ids.byteOffset, ids.length / 4);
        const c = compare(plan.size, app, new Uint32Array(appIds.buffer, appIds.byteOffset, appIds.length / 4), color, webIds);
        metrics.programs[pp.id] = { ...c, color: c.color.summary() };
        console.log(`${pp.id}: interior ${c.interior}, edge ${c.edge}, largest ΔE*ab ${c.color.maxDeltaE.toFixed(3)} ` +
          `(${c.color.over} over ${DELTA_E_JND}), another alpha ${c.color.alphaUnequal}, differing edge pixels ` +
          `${(100 * c.differShare).toFixed(3)} % of the image (reported), other IDs ${c.idMismatch}`);
        expect.soft(c.color.over, `${pp.id}: interior pixels over the color rule: ${c.color.describe()}`).toBe(0);
        expect.soft(c.color.alphaUnequal, `${pp.id}: interior pixels with another alpha: ${c.color.describe()}`).toBe(0);
        expect.soft(c.idMismatch, `${pp.id}: interior pixels with another ID`).toBe(0);
        if (density) {
          const visible = new Map<number, number>();
          for (let p = 0; p < webIds.length; p += 2) {
            if (webIds[p] !== pp.pick_id) continue;
            visible.set(webIds[p + 1], (visible.get(webIds[p + 1]) ?? 0) + 1);
          }
          expect([...visible.keys()].sort((a, b) => a - b)).toEqual(Array.from({ length: rasterCount }, (_, i) => i));
          const markers = [...visible.entries()].filter(([id]) => densityIds.has(id));
          expect(markers).toHaveLength(densityIds.size);
          expect(markers.every(([, count]) => count === 1), 'Each density marker occupies one pixel.').toBe(true);
        }
        for (const [x, y, item] of picks[pp.id]) {
          const p = 2 * (y * plan.size + x);
          expect(webIds[p], `${pp.id} program at ${x},${y}`).toBe(pp.pick_id);
          expect(webIds[p + 1], `${pp.id} item at ${x},${y}`).toBe(item);
        }
        fs.writeFileSync(info.outputPath(pp.id + '.color'), color);
        fs.writeFileSync(info.outputPath(pp.id + '.id'), ids);
      }
    } finally {
      site.close();
      await recordParityMetrics(info, `interp-${variant || 'base'}`, metrics);
    }
  });

  const fixture = process.env.CALIPER_INTERP_PIECES_OUT ?? path.join(REPO, 'cmake-build-release/tests/interp_pieces/out');
  const wasm = process.env.CALIPER_WASM_DIR ?? path.join(REPO, 'python/caliper/_web');
  const pageSnapshot = (id: string, info: Parameters<typeof appSideMissing>[0]) => {
    const file = path.join(fixture, id + '.snapshot.json');
    if (!fs.existsSync(file) || !VIEWS_FILES.every((f) => fs.existsSync(path.join(wasm, f))))
      appSideMissing(info, 'the native page snapshot or the WebAssembly views are absent');
    const snapshot = fs.readFileSync(file, 'utf8');
    const { instrument, open_in_app } = JSON.parse(snapshot).result;
    return (args: Record<string, unknown>) => args.known_blueprint && args.known_frame
      ? { id: 'unchanged', ok: true, result: { instrument, open_in_app, blueprint_version: args.known_blueprint, frame_version: args.known_frame } }
      : snapshot;
  };

  for (const [id, count, rows] of [['graph', 4, 1], ['examples_0', 200, 8], ['examples_1', 200, 8], ['logits', 10, 1]] as const) {
    test(`the browser ${id} panel fits its orthographic layout and label bounds`, async ({ page }, info) => {
      test.skip(info.project.name === 'canvas2d', 'Piece draws require WebGPU.');
      test.setTimeout(120_000);
      const app: MockApp = { snapshots: { 'layout-test': pageSnapshot(id, info) }, requests: [] };
      await mockApp(page, app, wasm);
      await page.setViewportSize({ width: 1600, height: 800 });
      await page.mouse.move(1, 1);
      await openBlueprint(page, 'layout-test');
      const layout = async () => {
        const panel = (await pageState(page))?.page?.panels?.[id];
        const rect = panel?.sceneRect;
        const labels: SceneLabel[] = panel?.labels ?? [];
        return {
          width: rect?.w ?? 0, height: rect?.h ?? 0, cameraMode: panel?.cameraMode,
          labels: rect ? labels.map((l): [string, number, number, number, number] =>
            [l.text, l.x0 - rect.x, l.y0 - rect.y, l.x1 - rect.x, l.y1 - rect.y]) : [],
        };
      };
      await expect.poll(async () => (await layout()).labels.length, { timeout: 60_000 }).toBe(count);
      const check = async () => {
        const state = await layout();
        expect(state.cameraMode).toBe('panzoom');
        expect(state.labels).toHaveLength(count);
        const ys = new Set(state.labels.map((l) => l[2]));
        expect(ys.size).toBe(rows);
        let overlaps = 0;
        for (let i = 0; i < count; ++i) {
          const [text, x0, y0, x1, y1] = state.labels[i];
          expect(text.length).toBeGreaterThan(0);
          expect(x0).toBeGreaterThanOrEqual(0); expect(y0).toBeGreaterThanOrEqual(0);
          expect(x1).toBeLessThanOrEqual(state.width); expect(y1).toBeLessThanOrEqual(state.height);
          for (const [, a0, b0, a1, b1] of state.labels.slice(i + 1))
            if (x0 < a1 && a0 < x1 && y0 < b1 && b0 < y1) ++overlaps;
        }
        expect(overlaps, `${id}: overlapping labels`).toBe(0);
        for (const y of ys) {
          const row = state.labels.filter((l) => l[2] === y);
          expect(row).toHaveLength(count / rows);
          const centers = row.map((l) => (l[1] + l[3]) / 2);
          expect((Math.max(...centers) - Math.min(...centers)) / state.width).toBeGreaterThanOrEqual(0.7);
        }
        return state;
      };
      const before = await check();
      await page.screenshot({ path: info.outputPath(`${id}-panel.png`) });
      await page.setViewportSize({ width: 1000, height: 640 });
      await expect.poll(async () => {
        const s = await layout();
        return s.width > 0 && s.width < before.width && s.labels.length === count &&
          s.labels.every((l) => l[3] <= s.width && l[4] <= s.height);
      }).toBe(true);
      await check();
      await page.screenshot({ path: info.outputPath(`${id}-resized.png`) });
    });
  }

  test('the browser blueprint page shows pointer hover labels and preserves local picks', async ({ page }, info) => {
    test.skip(info.project.name === 'canvas2d', 'Piece draws require WebGPU.');
    test.setTimeout(0);
    const expectPublished = expect.configure({ timeout: 0 });
    const panel = 'graph_selected';
    const snapshot = pageSnapshot(panel, info);
    const hoverFile = path.join(fixture, 'hover.json');
    if (!fs.existsSync(hoverFile)) appSideMissing(info, 'the native hover resource is absent');
    const program = JSON.parse(fs.readFileSync(hoverFile, 'utf8'));
    expect(program.instance.manifest.draw.text.hover).toEqual({ anchor: 33, string_offset: 32 });
    expect(program.instance.manifest.draw.text.selected).toEqual({ anchor: 32, param: 'selected_node', string_offset: 32 });
    const app: MockApp = { snapshots: { 'hover-test': snapshot }, requests: [] };
    await mockApp(page, app, wasm);
    await page.setViewportSize({ width: 800, height: 640 });
    await page.mouse.move(1, 1);
    await openBlueprint(page, 'hover-test');
    const facts = async () => (await pageState(page))?.page;
    const labels = async () => ((await facts())?.panels?.[panel]?.labels ?? []).map((l: SceneLabel) => l.text);
    await expectPublished.poll(labels).toContain('label 36');

    // The fixture supplies every feature disc, less the selected one with a different color.
    const nodes = program.resources.find((r: { resource: string }) => r.resource === 'nodes');
    expect(nodes).toBeDefined();
    const selected = program.params.selected_node;
    const nodeBytes = Buffer.from(nodes.bytes);
    let discs = 0;
    for (let i = 0; i < nodes.count; ++i)
      if (nodeBytes.readUInt32LE(i * nodes.stride + 20) === 1 && i !== selected) ++discs;
    const canvas = page.locator(PAGE_CANVAS);
    const scene = (await facts()).panels[panel].sceneRect;
    const bounds = (await canvas.boundingBox())!;
    const clip = { x: bounds.x + Math.round(scene.x), y: bounds.y + Math.round(scene.y),
      width: Math.floor(scene.w), height: Math.floor(scene.h) };
    let centers: { x: number; y: number; count: number }[] = [];
    await expectPublished.poll(async () => {
      centers = featureDiscs(decodePng(await page.screenshot({ clip })));
      return centers.length;
    }).toBe(discs);
    console.log(`[${info.project.name}] hover discs: ${centers.length} components of the mask, ${discs} feature discs in the fixture`);

    const hoverLabels = async () => (await labels()).filter((s: string) => /^label (3[2-9]|4[0-7])$/.test(s) && s !== 'label 36');
    const point = (i: number) => ({ x: clip.x + centers[i].x, y: clip.y + centers[i].y });
    const a = point(0), b = point(1);
    await page.mouse.move(a.x, a.y);
    await expectPublished.poll(hoverLabels).toHaveLength(1);
    const first = (await hoverLabels())[0];
    await page.mouse.move(b.x, b.y);
    await expectPublished.poll(hoverLabels).toHaveLength(1);
    await expectPublished.poll(async () => (await hoverLabels())[0]).not.toBe(first);
    const second = (await hoverLabels())[0];
    expect((await facts()).picks).toEqual({});
    expect((await facts()).states.selected_node).toBe(selected);
    await page.screenshot({ path: info.outputPath('hover-node.png') });
    await page.mouse.move(1, 1);
    await expectPublished.poll(hoverLabels).toHaveLength(0);
    expect(await labels()).toContain('label 36');
    await page.screenshot({ path: info.outputPath('hover-exit.png') });
    await page.mouse.click(b.x, b.y);
    await expectPublished.poll(async () => Object.keys((await facts()).picks)).toEqual([panel]);
    const picked = (await facts()).picks[panel];
    expect(second).toBe(`label ${32 + picked.item}`);
    expect(Object.fromEntries(picked.program_fields).index).toBe(picked.item);
    expect((await facts()).states.selected_node).toBe(picked.item);
    await page.mouse.move(1, 1);
    await expectPublished.poll(async () => (await labels()).filter((s: string) => /^label (3[2-9]|4[0-7])$/.test(s))).toEqual([second]);
    expect(app.requests.filter((r) => !r.name.startsWith('GET ') && !['instrument.list', 'page.snapshot'].includes(r.name))).toEqual([]);
  });
}

interface SceneLabel { text: string; x0: number; y0: number; x1: number; y1: number }

/** Finds the centers of the drawn feature discs by their visible color. */
function featureDiscs({ width, height, data }: ReturnType<typeof decodePng>) {
  const mask = new Uint8Array(width * height);
  for (let i = 0; i < mask.length; ++i) {
    const r = data[4 * i], g = data[4 * i + 1], b = data[4 * i + 2];
    if (g > r + 45 && g > b + 20 && b > r + 60 && g > 100) mask[i] = 1;
  }
  const found: { x: number; y: number; count: number }[] = [];
  for (let i = 0; i < mask.length; ++i) {
    if (!mask[i]) continue;
    const todo = [i];
    mask[i] = 0;
    let x = 0, y = 0, count = 0;
    while (todo.length) {
      const p = todo.pop()!, px = p % width, py = Math.floor(p / width);
      x += px; y += py; ++count;
      for (const [nx, ny] of [[px - 1, py], [px + 1, py], [px, py - 1], [px, py + 1]]) {
        if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;
        const next = ny * width + nx;
        if (!mask[next]) continue;
        mask[next] = 0;
        todo.push(next);
      }
    }
    found.push({ x: x / count + 0.5, y: y / count + 0.5, count });
  }
  return found.sort((a, b) => b.count - a.count);
}
