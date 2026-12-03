import fs from 'node:fs';
import path from 'node:path';
import type { Expect } from '../../web/node_modules/@playwright/test/index';
import { appSideMissing, recordParityMetrics, REPO, WEB, serve } from '../../web/test/util.js';
import { mockApp, openBlueprint, ready, VIEWS_FILES, type MockApp } from '../../web/test/blueprint-mock.js';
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

  for (const [id, count, rows] of [['graph', 4, 1], ['examples_0', 200, 8], ['examples_1', 200, 8], ['logits', 10, 1]] as const) {
    test(`the browser ${id} panel fits its orthographic layout and label bounds`, async ({ page }, info) => {
      test.skip(info.project.name === 'canvas2d', 'Piece draws require WebGPU.');
      const fixture = process.env.CALIPER_INTERP_PIECES_OUT ?? path.join(REPO, 'cmake-build-release/tests/interp_pieces/out');
      const wasm = process.env.CALIPER_WASM_DIR ?? path.join(REPO, 'python/caliper/_web');
      const available = fs.existsSync(path.join(fixture, `${id}.viewer.json`)) && VIEWS_FILES.every((f) => fs.existsSync(path.join(wasm, f)));
      if (!available) appSideMissing(info, 'the native layout fixture or the WebAssembly views are absent');
      test.setTimeout(120_000);
      const program = JSON.parse(fs.readFileSync(path.join(fixture, `${id}.viewer.json`), 'utf8'));
      for (const r of program.resources) { r.base64 = Buffer.from(r.bytes).toString('base64'); delete r.bytes; }
      const blueprint = {
        caliper_blueprint: 4, instrument: { title: 'Layout Test' },
        panel: [{ id, primitive: 'scene', bind: {}, options: { labels: true, scale_bar: false } }],
        program: [{ id, params: program.params }], layout: id,
      };
      const app: MockApp = { blueprints: { 'layout-test': blueprint }, data: { 'layout-test': {
        [id]: ready(id, 'scene', { scene: null, programs: [program] }),
      } }, requests: [] };
      await mockApp(page, app, wasm);
      await page.setViewportSize({ width: 1600, height: 800 });
      await page.mouse.move(1, 1);
      await openBlueprint(page, 'layout-test');
      const layout = () => page.evaluate((id) => {
        const mount = (window as any).caliperBlueprint?.programs.mounts.get(id);
        const canvas = (window as any).caliperBlueprint?.programs.canvasOf(id) as HTMLCanvasElement | undefined;
        const rect = canvas?.getBoundingClientRect();
        const stats = mount?.handle?.stats;
        return { width: rect?.width ?? 0, height: rect?.height ?? 0, orbit: stats?.pageOrbit,
          labels: JSON.parse(stats?.pageLabels ?? '[]') as [string, number, number, number, number][] };
      }, id);
      await expect.poll(async () => (await layout()).labels.length, { timeout: 60_000 }).toBe(count);
      const check = async () => {
        const state = await layout();
        expect(state.orbit).toBe('null');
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
      await expect.poll(async () => (await layout()).width).toBeLessThan(before.width);
      await expect.poll(async () => {
        const s = await layout();
        return s.labels.length === count && s.labels.every((l) => l[3] <= s.width && l[4] <= s.height);
      }).toBe(true);
      await check();
      await page.screenshot({ path: info.outputPath(`${id}-resized.png`) });
    });
  }

  test('the browser blueprint page shows pointer hover labels and preserves local picks', async ({ page }, info) => {
    test.skip(info.project.name === 'canvas2d', 'Piece draws require WebGPU.');
    const fixture = process.env.CALIPER_INTERP_PIECES_OUT ?? path.join(REPO, 'cmake-build-release/tests/interp_pieces/out');
    const wasm = process.env.CALIPER_WASM_DIR ?? path.join(REPO, 'python/caliper/_web');
    const available = fs.existsSync(path.join(fixture, 'hover.json')) && VIEWS_FILES.every((f) => fs.existsSync(path.join(wasm, f)));
    if (!available) appSideMissing(info, 'the native hover fixture or the WebAssembly views are absent');
    test.setTimeout(120_000);
    const program = JSON.parse(fs.readFileSync(path.join(fixture, 'hover.json'), 'utf8'));
    expect(program.instance.manifest.draw.text.hover).toEqual({ anchor: 33, string_offset: 32 });
    expect(program.instance.manifest.draw.text.selected).toEqual({ anchor: 32, param: 'selected_node', string_offset: 32 });
    for (const r of program.resources) { r.base64 = Buffer.from(r.bytes).toString('base64'); delete r.bytes; }
    const panel = program.id as string;
    const blueprint = {
      caliper_blueprint: 4, instrument: { title: 'Hover Test' },
      panel: [{ id: panel, primitive: 'scene', bind: {}, options: { labels: true, select: { state: 'selected_node', field: 'index' } } }],
      program: [{ id: panel, params: { selected_node: { state: 'selected_node', default: 4 } } }], layout: panel,
    };
    const app: MockApp = { blueprints: { 'hover-test': blueprint }, data: { 'hover-test': {
      [panel]: ready(panel, 'scene', { scene: null, programs: [program] }),
    } }, requests: [] };
    await mockApp(page, app, wasm);
    await page.setViewportSize({ width: 800, height: 640 });
    await page.mouse.move(1, 1);
    await openBlueprint(page, 'hover-test');
    await page.waitForFunction((id) => {
      const p = (window as any).caliperBlueprint?.debugState().programs[id]?.programs[0];
      return p?.module === 'running' && p.frames > 0;
    }, panel, { timeout: 60_000, polling: 'raf' });
    const labels = () => page.evaluate((id) => {
      const raw = (window as any).caliperBlueprint.programs.mounts.get(id)?.handle?.stats.pageLabels ?? '[]';
      return (JSON.parse(raw) as [string, ...number[]][]).map((label) => label[0]);
    }, panel);
    await expect.poll(labels).toContain('label 36');
    // The feature discs that the scan must find, from the fixture: the nodes of kind 1 (the `kind` field of
    // `nodes`, after `position: vec4<f32>` and `index: u32`, at byte 20), less the selected one. node_fs of
    // attribution_graph@1 draws a feature disc in palette[1], (0.25, 0.82, 0.65), which the mask below takes, and
    // mixes the selected node with white by 0.65, which the mask leaves out.
    const nodes = program.resources.find((r: { resource: string }) => r.resource === 'nodes');
    const nodeBytes = Buffer.from(nodes.base64, 'base64');
    const selected = blueprint.program[0].params.selected_node.default;
    let discs = 0;
    for (let i = 0; i < nodes.count; ++i)
      if (nodeBytes.readUInt32LE(i * nodes.stride + 20) === 1 && i !== selected) ++discs;
    // Feature discs have green pixels. Connected components give actual visible node centers.
    // The later click proves the hovered node's ID without a synthetic hover parameter.
    const scan = await page.evaluate(async ({ id, discs }) => {
      const canvas = (window as any).caliperBlueprint.programs.canvasOf(id) as HTMLCanvasElement;
      const probe = document.createElement('canvas'); probe.width = canvas.width; probe.height = canvas.height;
      const context = probe.getContext('2d', { willReadFrequently: true })!;
      const sample = () => {
        context.drawImage(canvas, 0, 0);
        const pixels = context.getImageData(0, 0, probe.width, probe.height).data;
        const mask = new Uint8Array(probe.width * probe.height);
        for (let i = 0; i < mask.length; ++i) {
          const r = pixels[4 * i], g = pixels[4 * i + 1], b = pixels[4 * i + 2];
          if (g > r + 45 && g > b + 20 && b > r + 60 && g > 100) mask[i] = 1;
        }
        const bounds = canvas.getBoundingClientRect(), found: { x: number; y: number; count: number }[] = [];
        for (let i = 0; i < mask.length; ++i) {
          if (!mask[i]) continue;
          const todo = [i]; mask[i] = 0;
          let x = 0, y = 0, count = 0;
          while (todo.length) {
            const p = todo.pop()!, px = p % probe.width, py = Math.floor(p / probe.width);
            x += px; y += py; ++count;
            for (const [nx, ny] of [[px - 1, py], [px + 1, py], [px, py - 1], [px, py + 1]]) {
              if (nx < 0 || ny < 0 || nx >= probe.width || ny >= probe.height) continue;
              const next = ny * probe.width + nx;
              if (mask[next]) { mask[next] = 0; todo.push(next); }
            }
          }
          found.push({ x: bounds.left + (x / count + 0.5) * bounds.width / probe.width,
            y: bounds.top + (y / count + 0.5) * bounds.height / probe.height, count });
        }
        return found.sort((a, b) => b.count - a.count);
      };
      // Each component is a disc: the wait ends at a frame that shows every disc, and the frame cap is a hang guard.
      let found: { x: number; y: number; count: number }[] = [];
      for (let frame = 0; frame < 120; ++frame) {
        await new Promise((resolve) => requestAnimationFrame(resolve));
        found = sample();
        if (found.length === discs) return { found, frame };
      }
      return { found, frame: -1 };
    }, { id: panel, discs });
    const centers = scan.found;
    console.log(`[${info.project.name}] hover discs: ${centers.length} components of the mask, ${discs} feature discs in the ` +
      `fixture, at frame ${scan.frame}; sizes ${centers.map((c) => c.count).join(', ')} px`);
    expect(centers.length, `the components of the mask are the fixture's feature discs (sizes ${centers.map((c) => c.count).join(', ')} px)`)
      .toBe(discs);
    const hoverLabels = async () => (await labels()).filter((s) => /^label (3[2-9]|4[0-7])$/.test(s) && s !== 'label 36');
    await page.mouse.move(centers[0].x, centers[0].y);
    await expect.poll(hoverLabels).toHaveLength(1);
    const first = (await hoverLabels())[0];
    await page.mouse.move(centers[1].x, centers[1].y);
    await expect.poll(hoverLabels).toHaveLength(1);
    await expect.poll(async () => (await hoverLabels())[0]).not.toBe(first);
    const second = (await hoverLabels())[0];
    expect(await page.evaluate(() => (window as any).caliperBlueprint.debugState().picks.length)).toBe(0);
    expect(await page.evaluate(() => (window as any).caliperBlueprint.programs.localState)).toEqual({});
    await page.screenshot({ path: info.outputPath('hover-node.png') });
    await page.mouse.move(1, 1);
    await expect.poll(hoverLabels).toHaveLength(0);
    expect(await labels()).toContain('label 36');
    await page.screenshot({ path: info.outputPath('hover-exit.png') });
    await page.mouse.click(centers[1].x, centers[1].y);
    await expect.poll(() => page.evaluate(() => (window as any).caliperBlueprint.debugState().picks.length)).toBe(1);
    const picked = await page.evaluate(() => (window as any).caliperBlueprint.debugState().picks[0].detail);
    expect(second).toBe(`label ${32 + picked.item}`);
    expect(picked.fields.index).toBe(picked.item);
    expect(await page.evaluate(() => (window as any).caliperBlueprint.programs.localState.selected_node)).toBe(picked.item);
    await page.mouse.move(1, 1);
    const nodeLabels = async () => (await labels()).filter((s) => /^label (3[2-9]|4[0-7])$/.test(s));
    await expect.poll(nodeLabels).toEqual([second]);
    expect(app.requests.filter((r) => ['state.set', 'selection.set', 'trace.run'].includes(r.name))).toEqual([]);
  });
}
