import { test, expect, type Page } from '@playwright/test';
import {
  PAGE_CANVAS, canvasPixels, clickCanvas, countColor, f64, mockApp, openBlueprint, pageState, panelData,
  rng, settled, snapshot, tensorSlot, type Json, type MockApp,
} from './blueprint-mock.js';
import { DELTA_E_JND, deltaEab } from './color.js';
import { CATEGORICAL, HOUSE_PIGMENTS, TOKENS } from '../src/render/palette.gen.js';

test.beforeEach(({}, info) => test.skip(info.project.name !== 'swiftshader', 'the production page uses the software WebGPU adapter here'));

const LINES = ['digit_0', 'digit_1', 'digit_2', 'digit_3', 'digit_4', 'digit_5', 'digit_6', 'digit_7'];

const MNIST_DASHBOARD: Json = {
  caliper_blueprint: 4,
  instrument: { title: 'MNIST Probe Dashboard' },
  state: [{ id: 'digit', type: 'integer', default: 0, min: 0, max: 9, title: 'Digit' }],
  source: [
    { id: 'loss', catalog: 'live:loss', history: 4096 },
    { id: 'loss_window', from: 'loss', transform: [{ op: 'window', steps: 4096 }] },
    { id: 'acc', catalog: 'live:accuracy', history: 4096 },
    { id: 'acc_window', from: 'acc', transform: [{ op: 'window', steps: 4096 }] },
    ...LINES.flatMap((l, idx) => [{ id: `${l}_raw`, catalog: 'live:probe.logits', history: 4096,
      transform: [{ op: 'slice', axis: 1, index: idx }, { op: 'reduce', axis: 0, fn: 'mean' }] },
      { id: l, from: `${l}_raw`, transform: [{ op: 'window', steps: 4096 }] }]),
  ],
  panel: [
    { id: 'digits', primitive: 'scene', title: 'Digit Accuracy Ring', options: { axes: false, up: '+y', select: { state: 'digit', field: 'digit' } } },
    { id: 'samples', primitive: 'scene', title: 'Probe Digits' },
    { id: 'loss_curve', primitive: 'series', title: 'Loss', bind: { x: 'loss_window.step', y: 'loss_window.value' },
      options: { x_label: 'Step', y_label: 'Loss' } },
    { id: 'acc_curve', primitive: 'series', title: 'Accuracy', bind: { x: 'acc_window.step', y: 'acc_window.value' },
      options: { x_label: 'Step', y_label: 'Accuracy' } },
    { id: 'class_scores', primitive: 'series', title: 'Probe Log-Probability by Digit',
      bind: { x: 'digit_0.step', y: LINES.map((l) => `${l}.value`) }, options: { x_label: 'Step', y_label: 'Mean Log-Prob', legend: true } },
  ],
  control: [{ id: 'ablate', kind: 'button', title: 'Ablate Filter conv1#3', bind: 'action:ablate' }],
  layout: { split: 'vertical', children: [
    { split: 'horizontal', ratio: 0.5, children: [
      { split: 'vertical', ratio: 0.45, children: ['digits', { split: 'vertical', ratio: 0.62, children: ['class_scores',
        { tabs: ['acc_curve', 'loss_curve'] }] }] }, 'samples'] }, 'ablate'] },
};

function mnistPanels(): Json[] {
  const random = rng(7);
  const steps = Array.from({ length: 60 }, (_, i) => 10 + 9 * i);
  const line = (id: string, f: (i: number) => number, index = 0) =>
    tensorSlot('y', `${id}.value`, f64(steps.map((_, i) => f(i))), { index, steps: f64(steps) });
  const x = (id: string) => tensorSlot('x', `${id}.step`, f64(steps));
  return [
    panelData('digits', 'scene'),
    panelData('samples', 'scene'),
    panelData('class_scores', 'series', [x('digit_0'), ...LINES.map((id, k) =>
      line(id, (i) => 0.03 + 0.005 * k + (k === 0 ? i / 1500 : 0) + 0.004 * random(), k))]),
    panelData('acc_curve', 'series', [x('acc_window'), line('acc_window', (i) => 0.2 + 0.7 * Math.tanh(i / 12) + 0.02 * random())]),
    panelData('loss_curve', 'series', [x('loss_window'), line('loss_window', (i) => 2.3 - 1.8 * Math.tanh(i / 20))]),
  ];
}

async function open(page: Page) {
  const instrument = 'mnist_dashboard';
  const panels = mnistPanels();
  const run_state = { attached: true, script: 'mnist.py', control: true, why_not: '', state: 'running', step: 541,
    params: [], actions: [{ name: 'ablate', help: '', running: false, queued: false }] };
  const app: MockApp = { snapshots: { [instrument]: (args) => snapshot(instrument, MNIST_DASHBOARD, {
    ...(args.known_blueprint === 'b1' ? { blueprint: undefined } : {}),
    frame: args.known_frame === 'f1' ? undefined : { panels, run_state },
  }) }, requests: [] };
  await mockApp(page, app);
  await page.setViewportSize({ width: 1280, height: 800 });
  await openBlueprint(page, instrument);
  return { app, s: await settled(page, 4) };
}

test('the dashboard fills the instrument area above its read-only control row', async ({ page }) => {
  const { app, s } = await open(page);
  const [x, y, w, h] = s.page.area;
  const control = s.page.controls.ablate;
  expect(control).toMatchObject({
    kind: 'button', text: 'Ablate Filter conv1#3', enabled: false,
    why: 'Caliper Web only reads: use Caliper App to change this control.',
    rect: { x, y: y + h - 30, w, h: 30 },
  });
  for (const id of ['samples', 'acc_curve']) {
    const rect = s.page.panels[id].rect;
    expect(rect.y + rect.h + 1).toBe(control.rect.y);
  }
  const px = await canvasPixels(page);
  expect(px.at(x + Math.round(w * 0.75), y + Math.round(h * 0.7)).slice(0, 3)).toEqual([...TOKENS.ground]);
  expect(px.at(x + 2, control.rect.y + 3).slice(0, 3)).toEqual([...TOKENS.ground]);
  await clickCanvas(page, control.rect);
  expect(app.requests.filter((r) => !r.name.startsWith('GET ')).map((r) => r.name)).toContain('page.snapshot');
  expect(app.requests.every((r) => r.name === 'page.snapshot' || r.name.startsWith('GET '))).toBe(true);
});

test('the chart draws the eight named series and the next palette color goes to accuracy', async ({ page }) => {
  const { app, s } = await open(page);
  await expect(page.locator(PAGE_CANVAS)).toHaveCount(1);
  const scores = s.page.panels.class_scores;
  expect(scores.info).toBe('60 steps  8 lines');
  expect(scores.lines).toEqual(LINES);
  const accuracy = s.page.panels.acc_curve;
  expect(accuracy.info).toMatch(/^60 steps  last /);
  expect(accuracy.lines).toEqual(['acc_window']);
  const palette = [...HOUSE_PIGMENTS, ...CATEGORICAL];
  const chart = scores.contentRect;
  const legend = { x: chart.x + chart.w / 2, y: chart.y, w: chart.w / 2, h: chart.h };
  const pixels = await canvasPixels(page);
  for (const color of palette.slice(1, 9)) expect(countColor(pixels, color, legend)).toBeGreaterThan(0);
  expect(countColor(pixels, palette[9], accuracy.contentRect)).toBeGreaterThan(0);
  expect(app.requests.every((r) => r.name === 'page.snapshot' || r.name.startsWith('GET '))).toBe(true);
});

test('a saved dashboard distinguishes Not Open from an offline source', async ({ page }) => {
  let openInApp = false;
  const instrument = 'mnist_dashboard';
  const offline = panelData('class_scores', 'series', [], { error: {
    code: 'resolve.unavailable', message: 'The live source live:probe.logits is not attached.', where: 'digit_0',
  } });
  const panels = mnistPanels().map((panel) => panel.panel === 'class_scores' ? offline : panel);
  const app: MockApp = { snapshots: { [instrument]: (args) => {
    const frameVersion = openInApp ? 'f2' : 'f1';
    return snapshot(instrument, MNIST_DASHBOARD, {
      ...(args.known_blueprint === 'b1' ? { blueprint: undefined } : {}),
      open_in_app: openInApp, frame_version: frameVersion,
      frame: args.known_frame === frameVersion && openInApp ? undefined : { panels },
    });
  } }, requests: [] };
  await mockApp(page, app);
  await page.setViewportSize({ width: 1280, height: 800 });
  await openBlueprint(page, instrument);
  const state = async () => (await pageState(page)).page.panels?.class_scores?.state;
  await expect.poll(state).toBe('Instrument not open in the app');
  const before = await pageState(page);
  expect(before.notOpen).toBe(true);
  expect(before.banner).toBe('The app does not have this instrument open. It shows data when the instrument is open in the app.');
  const [left, top, width] = before.page.area;
  const bottom = before.page.panels.digits.rect.y;
  const right = left + width;
  expect(bottom).toBeGreaterThan(top);
  const pixels = await canvasPixels(page);
  expect(pixels.at(Math.floor(right) - 1, Math.floor((top + bottom) / 2)).slice(0, 3)).toEqual([...TOKENS.plate]);

  // ImGui blends glyph coverage over the plate. Measure the visible ink in fully covered pixel equivalents.
  const [plateRed, plateGreen, plateBlue] = TOKENS.plate;
  const [inkRed, inkGreen, inkBlue] = TOKENS.secondary;
  let inkCoverage = 0;
  for (let y = Math.ceil(top); y < Math.floor(bottom); y++) {
    for (let x = Math.ceil(left); x < Math.floor(right); x++) {
      const [red, green, blue] = pixels.at(x, y);
      const coverage = (red - plateRed) / (inkRed - plateRed);
      if (coverage <= 0 || coverage > 1) continue;
      const expectedGreen = Math.round(plateGreen + coverage * (inkGreen - plateGreen));
      const expectedBlue = Math.round(plateBlue + coverage * (inkBlue - plateBlue));
      if (deltaEab(red, green, blue, red, expectedGreen, expectedBlue) <= DELTA_E_JND) inkCoverage += coverage;
    }
  }
  expect(inkCoverage).toBeGreaterThan(50);

  openInApp = true;
  await expect.poll(state).toBe('Source offline');
  const after = await pageState(page);
  expect(after.notOpen).toBe(false);
  expect(after.banner).toBe('');
  expect(after.page.panels.digits.rect.y).toBe(after.page.area[1]);
});
