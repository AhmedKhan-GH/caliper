// The pixel comparison of a whole instrument page between the app and Caliper Web, where both draw it with
// the app's own blueprint runtime: the MNIST probe dashboard as a short seeded run left it, recorded once into
// tests/draw_parity/dashboard. The app's side, tests/draw_parity/dashboard_parity_app.cpp (ctest
// caliper_draw_parity_dashboard_app), draws the recording with the runtime on Metal at 1280 by 750, as the app's
// blueprint page draws an open instrument (with its loading surfaces, project_loading.h), and writes
// what it drew from as an answer of page.snapshot (app/snapshot.json). Here the browser module's instrument page
// (session-page.ts) applies that answer and draws it with the same runtime, compiled to WebAssembly, on WebGPU,
// in a canvas whose instrument area is 1280 by 750. Nothing trains: both sides draw the recorded lines and the
// recorded resource versions.
//
// Both sides draw text with ImGui and the same embedded faces, so nothing is masked. The rules, applied to each
// panel, control and tab strip on its own (the app's rectangles) and to the rest of the area, with the one
// color rule of color.ts (a CIELAB difference ΔE*ab of at most 2.3 and the same alpha):
//   - the panel, control, tab and scene rectangles match the app, as do the tab and scene labels;
//   - each program draws the recorded step with the app's numbers of draws and instances, exactly;
//   - an interior pixel, whose 3 by 3 neighborhood is one color in both pictures, has the same color in both;
//   - an edge pixel may differ; the edge pixels that differ and take neither side are counted and recorded
//     (parity-metrics), not gated, as is the share of identical pixels.
// A second test draws the two pictures with the run paused (paused.rgba and paused_cover.rgba): the run's
// status strip above the panels and the run's state on the panel class_scores, which has no data, and the
// run's state over the whole instrument when no panel has data. Both sides draw these loading surfaces with
// the same code (src/host/pages/project_loading.h); the browser reads the run and what the surfaces read from
// the snapshot. The same rules apply, and the browser's page must be covered exactly when the app's is.
// The pictures and their difference are saved as parity-session-page.png under the shots folder and
// CALIPER_DRAW_PARITY_CAPTURES, and the figures as parity-metrics-session-page-<project>.json. Without the
// app's side (no Metal device, dashboard_out/skipped.txt, or no run) the test is skipped with the reason, and it
// fails with CALIPER_REQUIRE_PARITY_APP=1, as in CI. The canvas2d project has no WebGPU, and it is skipped.

import { test, expect, type Page } from '@playwright/test';
import fs from 'node:fs';
import path from 'node:path';
import { appSideMissing, recordParityMetrics, REPO, shotPath } from './util.js';
import {
  applySnapshot, areaPixels, capturePageFrame, comparePictures, MODULE_FILES, moreFrames, openSessionPage, pageStats,
  regionsOf, sideBySide, sizeArea, summarize, WASM, withSessionPage, type Json,
} from './session-page.js';

const APP = process.env.CALIPER_DASHBOARD_PARITY_DIR ?? path.join(REPO, 'cmake-build-release', 'tests', 'draw_parity', 'dashboard_out');
const CAPTURES = process.env.CALIPER_DRAW_PARITY_CAPTURES ?? '';
const W = 1280, H = 750;

test.describe.configure({ timeout: 0 });

let metrics: Record<string, unknown> | null = null;
let metricsName = 'session-page';
test.afterEach(async ({}, info) => {
  if (metrics) await recordParityMetrics(info, metricsName, metrics);
  metrics = null;
  metricsName = 'session-page';
});

test.beforeEach(({}, info) => {
  test.skip(info.project.name === 'canvas2d', 'the page draws with WebGPU, which the canvas2d project disables');
  if (!MODULE_FILES.every((f) => fs.existsSync(path.join(WASM, f)))) appSideMissing(info, `needs the WebAssembly views in ${WASM}`);
  const skipped = path.join(APP, 'skipped.txt');
  if (fs.existsSync(skipped)) appSideMissing(info, `the app's side skipped: ${fs.readFileSync(skipped, 'utf8').trim()}`);
  for (const f of ['snapshot.json', 'report.json', 'dashboard.rgba', 'snapshot_paused.json', 'paused.rgba',
    'snapshot_paused_cover.json', 'paused_cover.rgba'])
    if (!fs.existsSync(path.join(APP, 'app', f))) appSideMissing(info, `needs ${f} of caliper_draw_parity_dashboard_app in ${APP}`);
});

async function waitForDashboardDraws(page: Page, ids: { id: string; step: number }[], uncovered = false): Promise<void> {
  await page.waitForFunction(({ ids, uncovered }) => {
    const s = JSON.parse(((globalThis as any).M.caliperStats ?? {}).page ?? '{}');
    const progs = (s.programs ?? []) as Json[];
    const failed = progs.find((p) => ids.some((w) => p.id === w.id) &&
      (p.draw?.state === 'refused' || p.draw?.state === 'stopped'));
    if (failed) throw new Error(`Program ${failed.id} cannot draw: ${JSON.stringify(failed.draw)}`);
    return (!uncovered || s.covered === false) && ids.every((w) => progs.some((p) => p.id === w.id &&
      p.draw?.state === 'running' && p.draw.resource_step === w.step && p.draw.draws > 0));
  }, { ids, uncovered }, { timeout: 0 });
}

test("the MNIST dashboard draws in Caliper Web with the app's own runtime as in the app", { tag: '@nightly' }, ({ page }, info) => withSessionPage(page, async () => {
  metrics = {};
  const report = JSON.parse(fs.readFileSync(path.join(APP, 'app', 'report.json'), 'utf8')) as Json;
  const appPx = new Uint8Array(fs.readFileSync(path.join(APP, 'app', 'dashboard.rgba')));
  expect(report.width).toBe(W);
  expect(report.height).toBe(H);
  expect(appPx.length).toBe(W * H * 4);

  await openSessionPage(page, 'mnist_parity');
  await applySnapshot(page, fs.readFileSync(path.join(APP, 'app', 'snapshot.json'), 'utf8'));
  await sizeArea(page, W, H);

  // Every program draws the recorded step, with the app's draws and instances.
  const drawsApp: Record<string, { draws: number; instances: number; step: number }> = {};
  const programIds = (JSON.parse(fs.readFileSync(path.join(REPO, 'tests/draw_parity/dashboard/blueprint.json'), 'utf8')).program as Json[])
    .map((p) => p.id).sort();
  expect((report.programs as Json[]).map((p) => p.id).sort(), 'native program IDs match the recording').toEqual(programIds);
  for (const { id, draw } of report.programs as Json[]) {
    expect(draw.state, `${id}: the app ran the program`).toBe('running');
    expect(draw.resource_step, `${id}: the app drew the recorded step`).toBe(report.step);
    expect(draw.draws, `${id}: the app drew the program`).toBeGreaterThan(0);
    expect(Number.isInteger(draw.draws) && Number.isInteger(draw.instances)).toBe(true);
    drawsApp[id] = { draws: draw.draws, instances: draw.instances, step: draw.resource_step };
  }
  const wanted = Object.entries(drawsApp).map(([id, d]) => ({ id, step: d.step }));
  await waitForDashboardDraws(page, wanted);
  const { web, stats: st } = await capturePageFrame(page, { draws: drawsApp }, W, H);
  const drawsBrowser = Object.fromEntries((st.programs as Json[])
    .map(({ id, draw }) => [id, { draws: draw.draws, instances: draw.instances, step: draw.resource_step }]));
  metrics.programs = { app: drawsApp, browser: drawsBrowser };
  expect(drawsBrowser, 'each program draws as in the app').toEqual(drawsApp);

  // The layout: the rectangles of every panel and control are the app's.
  const rect = (r: Json) => [Math.round(r.x), Math.round(r.y), Math.round(r.w), Math.round(r.h)];
  const layoutApp = Object.fromEntries((report.layout as Json[]).map((l) => [l.id, rect(l.rect)]));
  const layoutWeb = Object.fromEntries((st.layout as Json[]).map((l) => [l.id, rect(l.rect)]));
  metrics.layout = { app: layoutApp, browser: layoutWeb };
  expect(layoutWeb, 'the layout of the panels and controls').toEqual(layoutApp);

  const [ax, ay] = st.area as number[];
  const relative = (r: Json) => ({ x: r.x - ax, y: r.y - ay, w: r.w, h: r.h });
  const tabs = (list: Json[], toArea: (r: Json) => Json) => list.map(({ path, labels, active, bar }) => ({
    path, labels, active, bar: rect(toArea(bar)),
  }));
  expect(tabs(st.tabs, relative), 'the tabs and their labels').toEqual(tabs(report.tabs, (r) => r));
  const scenePanels = Object.entries(st.panels as Record<string, Json>).filter(([, panel]) => panel.sceneRect);
  const scenes = Object.fromEntries(scenePanels.map(([id, p]) => {
    const { x, y, w, h } = relative(p.sceneRect);
    return [id, [x, y, w, h]];
  }));
  metrics.scenes = { app: report.scenes, browser: scenes };
  expect(scenes, 'the scenes use the app rectangles').toEqual(report.scenes);
  const labels = (list: Json[], x: number, y: number) => list
    .map((l) => [l.text, l.x0 - x, l.y0 - y, l.x1 - x, l.y1 - y])
    .sort((a, b) => a.join().localeCompare(b.join()));
  const pageLabels = Object.fromEntries(scenePanels.map(([id, p]) => [id, labels(p.labels, ax, ay)]));
  const appLabels = Object.fromEntries(Object.entries(report.labels as Record<string, Json[]>)
    .map(([id, list]) => [id, labels(list, 0, 0)]));
  expect(pageLabels, 'the scene labels have the app text and boxes').toEqual(appLabels);

  // The pictures, region by region.
  const { names, kinds, region } = regionsOf(W, H, [
    ...(report.layout as Json[]).map((l) => ({ name: l.id, kind: l.control ? 'control' : 'panel', rect: l.rect })),
    ...(report.tabs as Json[]).map((t) => ({ name: `tabs ${t.path}`, kind: 'tabs', rect: t.bar })),
  ]);
  const c = comparePictures(W, H, appPx, web, region, names);
  const png = sideBySide(W, H, appPx, web, c.diff);
  fs.writeFileSync(shotPath(info, 'parity-session-page'), png);
  if (CAPTURES) {
    fs.mkdirSync(CAPTURES, { recursive: true });
    fs.writeFileSync(path.join(CAPTURES, `parity-session-page-${info.project.name}.png`), png);
  }
  const s = summarize(c, names, kinds, W, H);
  metrics.picture = s.picture;
  metrics.regions = s.regions;
  console.log(`[${info.project.name}] dashboard: interior, ${s.line}`);
  expect(s.failed, 'every region within its rule').toEqual([]);
}));

test("the MNIST dashboard shows a paused run in Caliper Web as in the app", { tag: '@nightly' }, ({ page }, info) => withSessionPage(page, async () => {
  metrics = {};
  metricsName = 'session-page-paused';
  const report = JSON.parse(fs.readFileSync(path.join(APP, 'app', 'report.json'), 'utf8')) as Json;
  const failed: string[] = [];
  for (const name of ['paused', 'paused_cover']) {
    const facts = report[name] as Json;
    expect(facts, `report.json holds the facts of ${name}`).toBeTruthy();
    const appPx = new Uint8Array(fs.readFileSync(path.join(APP, 'app', `${name}.rgba`)));
    expect(appPx.length).toBe(W * H * 4);
    // A fresh page for each picture, as the app's tool draws each with a fresh runtime.
    await openSessionPage(page, 'mnist_parity');
    await applySnapshot(page, fs.readFileSync(path.join(APP, 'app', `snapshot_${name}.json`), 'utf8'));
    await sizeArea(page, W, H);
    if (facts.covered) {
      await page.waitForFunction(() => JSON.parse(((globalThis as any).M.caliperStats ?? {}).page ?? '{}').covered === true,
        null, { timeout: 0 });
    } else {
      // The programs draw the recorded step, as in the app's picture, and the instrument opens.
      const wanted = (report.programs as Json[]).filter((p) => p.draw).map((p) => ({ id: p.id, step: p.draw.resource_step }));
      await waitForDashboardDraws(page, wanted, true);
    }
    await moreFrames(page, 3);
    const st = await pageStats(page);
    expect(st.covered, `${name}: the page is covered as the app's is`).toBe(facts.covered);
    const rect = (r: Json) => [Math.round(r.x), Math.round(r.y), Math.round(r.w), Math.round(r.h)];
    const layoutApp = Object.fromEntries((facts.layout as Json[]).map((l) => [l.id, rect(l.rect)]));
    const layoutWeb = Object.fromEntries((st.layout as Json[]).map((l) => [l.id, rect(l.rect)]));
    expect(layoutWeb, `${name}: the layout of the panels and controls`).toEqual(layoutApp);
    const web = await areaPixels(page, W, H);
    const { names, kinds, region } = regionsOf(W, H,
      (facts.layout as Json[]).map((l) => ({ name: l.id, kind: l.control ? 'control' : 'panel', rect: l.rect })));
    const c = comparePictures(W, H, appPx, web, region, names);
    const png = sideBySide(W, H, appPx, web, c.diff);
    fs.writeFileSync(shotPath(info, `parity-session-page-${name}`), png);
    if (CAPTURES) {
      fs.mkdirSync(CAPTURES, { recursive: true });
      fs.writeFileSync(path.join(CAPTURES, `parity-session-page-${name}-${info.project.name}.png`), png);
    }
    const sm = summarize(c, names, kinds, W, H);
    metrics[name] = { picture: sm.picture, regions: sm.regions, covered: st.covered };
    console.log(`[${info.project.name}] dashboard ${name}: interior, ${sm.line}`);
    failed.push(...sm.failed.map((f) => `${name} ${f}`));
  }
  expect(failed, 'every region of both pictures within its rule').toEqual([]);
}));
