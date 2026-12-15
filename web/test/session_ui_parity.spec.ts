// The pixel comparison of UI piece panels between the app and Caliper Web, where both draw them with the app's
// own blueprint runtime. The app's side, tests/ui_parity/ui_parity_app.cpp (ctest caliper_ui_parity_app), draws
// four blueprints with the runtime on Metal and writes, beside each picture, the answer of page.snapshot that
// the runtime drew from (report.json: snapshot_healthy, snapshot_error, interaction.snapshot, vector.snapshot).
// Here the browser module's instrument page (session-page.ts) applies each answer and draws it with the same
// runtime on WebGPU, in a canvas whose instrument area is the app's size:
//   - healthy: a UI piece with text, a slider, a row, a checkbox, buttons, a segmented control, a progress
//     bar, a plot over bound series data and a canvas, before and after a click on its "Boost +0.5" button,
//     which the page applies to its own values only, as the page that it replaces does;
//   - error_card: a piece that trips program.ui_over_memory in the middle of a plot, and its error card;
//   - interaction: an interactive canvas, an image over a 28 by 28 tensor and a heatmap plot;
//   - vector: a 2-D vector surface with holed paths, curves, joins, transforms and aligned text.
// The layout's rectangles are the app's, and each panel's interior pixels have the app's color under the one
// color rule of color.ts (ΔE*ab of at most 2.3 and the same alpha); edge pixels that take neither side are
// counted and recorded, not gated. Both sides draw text with ImGui and the same faces, so nothing is masked.
// The pictures are saved as parity-session-ui-<case>.png, and the figures as parity-metrics-session-ui-<project>.json.
// Without the app's side the test is skipped with the reason, and it fails with CALIPER_REQUIRE_PARITY_APP=1.

import { test, expect } from '@playwright/test';
import fs from 'node:fs';
import path from 'node:path';
import { appSideMissing, recordParityMetrics, REPO, shotPath } from './util.js';
import {
  applySnapshot, areaPixels, comparePictures, MODULE_FILES, moreFrames, openSessionPage, pageStats, regionsOf, sideBySide,
  sizeArea, summarize, WASM, type Json,
} from './session-page.js';

const APP = process.env.CALIPER_UI_PARITY_DIR ?? path.join(REPO, 'cmake-build-release', 'tests', 'ui_parity', 'out');
const CAPTURES = process.env.CALIPER_DRAW_PARITY_CAPTURES ?? '';

let metrics: Record<string, unknown> | null = null;
test.afterEach(async ({}, info) => {
  if (metrics) await recordParityMetrics(info, 'session-ui', metrics);
  metrics = null;
});

test.beforeEach(({}, info) => {
  test.skip(info.project.name === 'canvas2d', 'the page draws with WebGPU, which the canvas2d project disables');
  if (!MODULE_FILES.every((f) => fs.existsSync(path.join(WASM, f)))) appSideMissing(info, `needs the WebAssembly views in ${WASM}`);
  const skipped = path.join(APP, 'skipped.txt');
  if (fs.existsSync(skipped)) appSideMissing(info, `the app's side skipped: ${fs.readFileSync(skipped, 'utf8').trim()}`);
  if (!fs.existsSync(path.join(APP, 'app', 'report.json'))) appSideMissing(info, `needs report.json of caliper_ui_parity_app in ${APP}`);
});

test("UI piece panels draw in Caliper Web with the app's own runtime as in the app", async ({ page }, info) => {
  test.setTimeout(240_000);
  metrics = {};
  const report = JSON.parse(fs.readFileSync(path.join(APP, 'app', 'report.json'), 'utf8')) as Json;
  const W = report.width as number, H = report.height as number;
  // The healthy piece's "Boost +0.5" button, clicked as the app's tool clicks it: the click stays in the browser,
  // and the piece's state writes go to the page's own values, as on the page that this one replaces.
  const boost = async () => {
    const box = await page.locator('#c').boundingBox();
    const st = await pageStats(page);
    const x = (box?.x ?? 0) + st.area[0] + report.button_click.x, y = (box?.y ?? 0) + st.area[1] + report.button_click.y;
    await page.mouse.move(x, y);
    await page.mouse.down();
    await moreFrames(page, 1);
    await page.mouse.up();
    await moreFrames(page, 1);
    await page.mouse.move(1, (box?.y ?? 0) + (box?.height ?? 0) + 40);   // off the canvas, as the tool parks it
  };
  const cases: { name: string; snapshot: Json; layout: Json[]; act?: () => Promise<void>; states?: Json }[] = [
    { name: 'healthy_before', snapshot: report.snapshot_healthy, layout: report.panels },
    { name: 'healthy_after', snapshot: report.snapshot_healthy, layout: report.panels, act: boost, states: report.states_after },
    { name: 'error_card', snapshot: report.snapshot_error, layout: report.panels_error },
    { name: 'interaction_before', snapshot: report.interaction.snapshot, layout: report.interaction.layout },
    { name: 'vector_before', snapshot: report.vector.snapshot, layout: report.vector.layout },
  ];
  for (const c of cases) expect(c.snapshot, `report.json holds the page.snapshot answer of ${c.name}`).toBeTruthy();

  await openSessionPage(page, 'ui_parity');
  const failed: string[] = [];
  for (const k of cases) {
    const appPx = new Uint8Array(fs.readFileSync(path.join(APP, 'app', `${k.name}.rgba`)));
    expect(appPx.length).toBe(W * H * 4);
    if (!k.act) {
      await applySnapshot(page, JSON.stringify(k.snapshot));
      await sizeArea(page, W, H);
    }
    // The page settles: no shown panel waits for data, and the pieces have drawn.
    await page.waitForFunction(() => {
      const s = JSON.parse(((globalThis as any).M.caliperStats ?? {}).page ?? '{}');
      return s.covered === false && Object.values(s.panels ?? {}).every((p: any) => p.prepared);
    }, null, { timeout: 60_000 });
    if (k.act) await k.act();
    await moreFrames(page, 4);
    const st = await pageStats(page);
    if (k.states) expect(st.states, `${k.name}: the page's own states after the click, as the app's`).toEqual(k.states);
    const rect = (r: Json) => [Math.round(r.x), Math.round(r.y), Math.round(r.w), Math.round(r.h)];
    const layoutApp = Object.fromEntries(k.layout.map((l) => [l.id, rect(l.rect)]));
    const layoutWeb = Object.fromEntries((st.layout as Json[]).map((l) => [l.id, rect(l.rect)]));
    expect(layoutWeb, `${k.name}: the layout`).toEqual(layoutApp);
    const web = await areaPixels(page, W, H);
    const { names, kinds, region } = regionsOf(W, H, k.layout.map((l) => ({ name: l.id, kind: 'panel', rect: l.rect })));
    const cmp = comparePictures(W, H, appPx, web, region, names);
    const png = sideBySide(W, H, appPx, web, cmp.diff);
    fs.writeFileSync(shotPath(info, `parity-session-ui-${k.name}`), png);
    if (CAPTURES) {
      fs.mkdirSync(CAPTURES, { recursive: true });
      fs.writeFileSync(path.join(CAPTURES, `parity-session-ui-${k.name}-${info.project.name}.png`), png);
    }
    const s = summarize(cmp, names, kinds, W, H);
    metrics[k.name] = { picture: s.picture, regions: s.regions };
    console.log(`[${info.project.name}] session ui ${k.name}: ${s.line}`);
    failed.push(...s.failed.map((f) => `${k.name} ${f}`));
  }
  expect(failed, 'every region of every case within its rule').toEqual([]);
});
