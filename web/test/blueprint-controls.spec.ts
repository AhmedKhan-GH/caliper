import { test, expect } from '@playwright/test';
import {
  PAGE_CANVAS, clickCanvas, columnSlot, mockApp, openBlueprint, pageState, panelData, settled, snapshot,
  type Json, type MockApp,
} from './blueprint-mock.js';

test.beforeEach(({}, info) => test.skip(info.project.name !== 'swiftshader', 'the production page uses the software WebGPU adapter here'));

test('button labels follow the run and the disabled buttons send no writes', async ({ page }, info) => {
  const controls = [
    { id: 'clamp', kind: 'button', title: 'Apply Clamp', bind: 'action:apply_clamp' },
    { id: 'reset', kind: 'button', title: 'Feature Reset', bind: 'action:reset' },
    { id: 'generate', kind: 'button', title: 'Token Generation', bind: 'action:generate' },
    { id: 'pause', kind: 'button', title: 'Pause', bind: 'run:pause' },
  ];
  const blueprint = {
    caliper_blueprint: 4, instrument: { title: 'Button Controls' },
    control: controls, layout: { split: 'vertical', children: controls.map((c) => c.id) },
  };
  const why = 'Caliper Web only reads: use Caliper App to change this control.';
  let runState = 'running';
  let version = 'f1';
  const app: MockApp = { snapshots: { buttons: (args) => snapshot('buttons', blueprint, {
    ...(args.known_blueprint === 'b1' ? { blueprint: undefined } : {}),
    frame_version: version,
    frame: args.known_frame === version ? undefined : { run_state: {
      attached: true, script: 'fixture.py', control: true, why_not: '', state: runState, step: 10, params: [],
      actions: controls.slice(0, 3).map((c) => ({ name: c.bind.slice(7), help: '', running: false, queued: false })),
    } },
  }) }, requests: [] };
  await mockApp(page, app);
  await openBlueprint(page, 'buttons');
  const facts = () => pageState(page).then((s) => s.page.controls);
  const expected = controls.map((c) => ({ text: c.title, enabled: false, why }));
  await expect.poll(async () => {
    const current = await facts();
    return controls.map((c) => current?.[c.id]);
  }).toMatchObject(expected);

  const row = (await facts()).clamp.rect;
  const canvas = page.locator(PAGE_CANVAS);
  const clip = { x: row.x, y: row.y + row.h, width: row.w, height: 80 };
  const before = await page.screenshot({ clip });
  await canvas.hover({ position: { x: row.x + row.w / 2, y: row.y + row.h / 2 } });
  await expect.poll(async () => (await page.screenshot({ clip })).equals(before)).toBe(false);
  await canvas.screenshot({ path: info.outputPath('plain-buttons.png') });
  await clickCanvas(page, row);
  expect((await facts()).clamp.enabled).toBe(false);
  expect(app.requests.filter((r) => !r.name.startsWith('GET ')).every((r) => r.name === 'page.snapshot')).toBe(true);

  runState = 'paused';
  version = 'f2';
  await expect.poll(async () => {
    const current = await facts();
    return controls.map((c) => current?.[c.id]);
  }).toMatchObject([...expected.slice(0, 3), { text: 'Resume', enabled: false, why }]);
});

test('a series reads table:signal and bound text reflects local state', async ({ page }) => {
  const blueprint = {
    caliper_blueprint: 4,
    instrument: { title: 'Signal Gain Explorer' },
    source: [{ id: 'signal', catalog: 'table:signal' }],
    state: [
      { id: 'gain', title: 'Gain', type: 'number', default: 1.5, min: 1.5, max: 2.75 },
      { id: 'boost_clicks', title: 'Boost Clicks', type: 'integer', default: 0, min: 0, max: 4 },
    ],
    panel: [
      { id: 'signal_plot', primitive: 'series', title: 'Signal', bind: { x: 'signal.step', y: 'signal.raw' } },
      { id: 'summary', primitive: 'text', title: 'Shared State', bind: { value: 'signal.raw' }, options: {
        format: 'Latest {value:.3f}  |  Gain {gain:.2f}  |  Boosts {boosts:d}',
        fields: { gain: { state: 'gain' }, boosts: { state: 'boost_clicks' } },
      } },
    ],
    control: [
      { id: 'gain_slider', kind: 'slider', title: 'Gain', bind: 'state:gain', options: { min: 1.5, max: 2.75, step: 1.25 } },
      { id: 'boost_slider', kind: 'slider', title: 'Boosts', bind: 'state:boost_clicks', options: { min: 0, max: 4, step: 4 } },
    ],
    layout: { split: 'vertical', children: ['signal_plot', 'summary', 'gain_slider', 'boost_slider'] },
  };
  const raw = columnSlot('y', 'signal.raw', 'DOUBLE', [0.05, 0.24, -0.3, 0.7452]);
  const panels = [
    panelData('signal_plot', 'series', [columnSlot('x', 'signal.step', 'BIGINT', [1, 2, 3, 4]), raw]),
    panelData('summary', 'text', [{ ...raw, slot: 'value' }]),
  ];
  let version = 'f1';
  const app: MockApp = { snapshots: { signal: (args) => snapshot('signal', blueprint, {
    ...(args.known_blueprint === 'b1' ? { blueprint: undefined } : {}),
    frame_version: version,
    frame: args.known_frame === version ? undefined : { panels, states: { gain: 1.5, boost_clicks: 0 } },
  }) }, requests: [] };
  await mockApp(page, app);
  await page.setViewportSize({ width: 960, height: 480 });
  await openBlueprint(page, 'signal');
  const s = await settled(page, 2);
  await expect(page.locator(PAGE_CANVAS)).toHaveCount(1);
  expect(s.page.panels.signal_plot).toMatchObject({ state: null, info: '4 steps  last 0.7452' });
  expect(s.page.panels.summary.text).toBe('Latest 0.745  |  Gain 1.50  |  Boosts 0');

  const canvas = page.locator(PAGE_CANVAS);
  const setHigh = ({ x, y, w, h }: Json) =>
    canvas.click({ position: { x: x + 0.95 * w, y: y + h / 2 } });
  await setHigh(s.page.controls.gain_slider.rect);
  await setHigh(s.page.controls.boost_slider.rect);
  const summary = async () => (await pageState(page)).page.panels.summary.text;
  await expect.poll(summary).toBe('Latest 0.745  |  Gain 2.75  |  Boosts 4');
  version = 'f2';
  await expect.poll(async () => (await pageState(page)).page.frameVersion).toBe('f2');
  expect(await summary()).toBe('Latest 0.745  |  Gain 2.75  |  Boosts 4');
  expect(app.requests.filter((r) => !r.name.startsWith('GET ')).every((r) => r.name === 'page.snapshot')).toBe(true);
});
