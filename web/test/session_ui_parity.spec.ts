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
//   - interaction: a canvas, tensor image and heatmap plot before and after pointer and wheel input;
//   - vector: a 2-D vector surface before and after a hit test and transformed drag.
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
  applySnapshot, capturePageFrame, comparePictures, MODULE_FILES, moreFrames, openSessionPage, pageStats, regionsOf, sideBySide,
  sizeArea, summarize, WASM, withSessionPage, type Json,
} from './session-page.js';

const APP = process.env.CALIPER_UI_PARITY_DIR ?? path.join(REPO, 'cmake-build-release', 'tests', 'ui_parity', 'out');
const CAPTURES = process.env.CALIPER_DRAW_PARITY_CAPTURES ?? '';

test.describe.configure({ timeout: 0 });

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

test("UI piece panels draw in Caliper Web with the app's own runtime as in the app", { tag: '@nightly' }, ({ page }, info) => withSessionPage(page, async () => {
  metrics = {};
  const report = JSON.parse(fs.readFileSync(path.join(APP, 'app', 'report.json'), 'utf8')) as Json;
  const W = report.width as number, H = report.height as number;
  const errors: Error[] = [];
  const writes: string[] = [];
  page.on('pageerror', (error) => errors.push(error));
  page.on('request', (request) => {
    if (request.method() === 'POST') writes.push(new URL(request.url()).pathname);
  });

  const move = async (x: number, y: number, steps = 1) => {
    const box = (await page.locator('#c').boundingBox())!;
    const st = await pageStats(page);
    await page.mouse.move(box.x + st.area[0] + x, box.y + st.area[1] + y, { steps });
  };
  const click = async ({ x, y, shift }: { x: number; y: number; shift?: boolean }) => {
    await move(x, y);
    await moreFrames(page, 1);
    if (shift) await page.keyboard.down('Shift');
    await page.mouse.down();
    await moreFrames(page, 1);
    await page.mouse.up();
    await moreFrames(page, 1);
    if (shift) await page.keyboard.up('Shift');
  };
  const waitStates = async (panel: string, states: Json) => {
    await expect.poll(async () => {
      const st = await pageStats(page);
      const ui = st.uiPieces?.[panel];
      if (ui?.stopped || ui?.errorCard) throw new Error(`Panel ${panel} cannot draw: ${JSON.stringify(ui)}`);
      return st.states;
    }, { timeout: 0 }).toMatchObject(states);
  };
  const interaction = async () => {
    const { actions, after_states: state, panel_id: panel } = report.interaction;
    await click(actions.pad_click);
    await waitStates(panel, { pad_x: state.pad_x, pad_y: state.pad_y, pad_clicks: state.pad_clicks, pad_shift: state.pad_shift });
    await move(actions.pad_wheel.x, actions.pad_wheel.y);
    await page.mouse.wheel(0, -Math.round(actions.pad_wheel.delta * 100));
    await waitStates(panel, { pad_wheel: state.pad_wheel });
    await click(actions.digit_click);
    await waitStates(panel, { selected_tex: state.selected_tex });
    await click(actions.plot_click);
    await waitStates(panel, state);
  };
  const vector = async () => {
    const { actions, after_states: state, panel_id: panel } = report.vector;
    await click(actions.oval_click);
    await waitStates(panel, { selected_id: state.selected_id });
    const drag = actions.handle_drag;
    await move(drag.start_x, drag.start_y);
    await moreFrames(page, 2);
    await page.mouse.down();
    await moreFrames(page, 2);
    await move(drag.end_x, drag.end_y, 5);
    await waitStates(panel, { handle_x: state.handle_x, handle_y: state.handle_y });
    await page.mouse.up();
    await waitStates(panel, state);
  };
  const cases: {
    name: string; snapshot?: Json; layout: Json[]; act?: () => Promise<void>; states?: Json; widgets?: Json[]; error?: Json;
  }[] = [
    { name: 'healthy_before', snapshot: report.snapshot_healthy, layout: report.panels,
      states: report.states_before, widgets: report.widgets },
    { name: 'healthy_after', layout: report.panels, act: () => click(report.button_click), states: report.states_after },
    { name: 'error_card', snapshot: report.snapshot_error, layout: report.panels_error, error: report.error },
    { name: 'interaction_before', snapshot: report.interaction.snapshot, layout: report.interaction.layout,
      states: report.interaction.before_states, widgets: report.interaction.widgets_before },
    { name: 'interaction_after', layout: report.interaction.layout, act: interaction, states: report.interaction.after_states },
    { name: 'vector_before', snapshot: report.vector.snapshot, layout: report.vector.layout,
      states: report.vector.before_states, widgets: report.vector.widgets_before },
    { name: 'vector_after', layout: report.vector.layout, act: vector, states: report.vector.after_states },
  ];
  await openSessionPage(page, 'ui_parity');
  const failed: string[] = [];
  for (const k of cases) {
    const appPx = new Uint8Array(fs.readFileSync(path.join(APP, 'app', `${k.name}.rgba`)));
    expect(appPx.length).toBe(W * H * 4);
    if (!k.act) {
      expect(k.snapshot, `report.json holds the page.snapshot answer of ${k.name}`).toBeTruthy();
      await applySnapshot(page, JSON.stringify(k.snapshot));
      await sizeArea(page, W, H);
    }
    const panel = k.layout[0].id as string;
    await page.waitForFunction(({ panel, errorCard }) => {
      const s = JSON.parse(((globalThis as any).M.caliperStats ?? {}).page ?? '{}');
      const ui = s.uiPieces?.[panel];
      if (ui?.stopped || (!errorCard && ui?.errorCard)) throw new Error(`Panel ${panel} cannot draw: ${JSON.stringify(ui)}`);
      return s.covered === false && ui?.errorCard === errorCard && (errorCard || ui.canvasPrimitivesDrawn > 0);
    }, { panel, errorCard: Boolean(k.error) }, { timeout: 0 });
    if (k.act) await k.act();
    await page.mouse.move(1, 1);
    await moreFrames(page, 4);
    const { web, stats: st } = await capturePageFrame(page, { panel }, W, H);
    if (k.states) expect(st.states, `${k.name}: local states match the app`).toEqual(k.states);
    const ui = st.uiPieces[panel];
    if (k.error) {
      expect(ui, `${k.name}: the error card matches the app`).toMatchObject({
        errorCard: true, code: k.error.code, line: k.error.line,
      });
    } else {
      expect(ui.errorCard, `${k.name}: the piece can draw`).toBe(false);
      expect(ui.canvasPrimitivesDrawn, `${k.name}: the piece draws its canvas`).toBeGreaterThan(0);
    }
    if (k.widgets) {
      const widgets = (source: Json[], x: number, y: number) => source.map(({ kind, label, rect }) => ({
        kind, label, rect: [rect[0] - x, rect[1] - y, rect[2], rect[3]].map(Math.round),
      }));
      expect(widgets(ui.widgets, st.area[0], st.area[1]), `${k.name}: the widgets`).toEqual(widgets(k.widgets, 0, 0));
    }
    const rect = (r: Json) => [Math.round(r.x), Math.round(r.y), Math.round(r.w), Math.round(r.h)];
    const layoutApp = Object.fromEntries(k.layout.map((l) => [l.id, rect(l.rect)]));
    const layoutWeb = Object.fromEntries((st.layout as Json[]).map((l) => [l.id, rect(l.rect)]));
    expect(layoutWeb, `${k.name}: the layout`).toEqual(layoutApp);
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
    console.log(`[${info.project.name}] ui parity: interior ${k.name}, ${s.line}`);
    failed.push(...s.failed.map((f) => `${k.name} ${f}`));
  }
  expect(failed, 'every region of every case within its rule').toEqual([]);
  expect(writes, 'the module page sends no writes').toEqual([]);
  expect(errors, 'the module page stays active').toEqual([]);
}));
