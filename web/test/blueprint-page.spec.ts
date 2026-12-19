import { test, expect, type Page } from '@playwright/test';
import fs from 'node:fs';
import path from 'node:path';
import {
  ORIGIN, PAGE_CANVAS, TOKEN, VIEWS_FILES, canvasPixels, clickCanvas, columnSlot, countColor, f32,
  mockApp, openBlueprint, pageState, panelData, rng, settled, shownPanels, snapshot, tableSlot, tensorSlot,
  type Json, type MockApp,
} from './blueprint-mock.js';
import { REPO, shotPath } from './util.js';
import { HOUSE_PIGMENTS, TOKENS } from '../src/render/palette.gen.js';

const DASHBOARD = {
  caliper_blueprint: 4,
  instrument: { title: 'Run 42' },
  source: [{ id: 'metrics', catalog: 'table:run42_metrics' }, { id: 'attn', catalog: 'tensor:attn_weights' }],
  panel: [
    { id: 'curves', primitive: 'series', title: 'Loss and accuracy',
      bind: { x: 'metrics.step', y: ['metrics.loss', 'metrics.accuracy'] }, options: { x_label: 'Step', y_log: true } },
    { id: 'attention', primitive: 'heatmap', title: 'Mean attention of layer 0', bind: { values: 'attn' },
      options: { colormap: 'magma', range: [0, 1], x_label: 'Key', y_label: 'Query' } },
    { id: 'rows', primitive: 'table', bind: { rows: 'metrics' }, options: { columns: ['step', 'loss'] } },
  ],
  layout: { split: 'vertical', ratio: 0.65, children: [{ split: 'horizontal', children: ['curves', 'attention'] }, 'rows'] },
};

function dashboardPanels(rowCount = 4000, generation = 1): Json[] {
  const random = rng(42);
  const step = Array.from({ length: 4000 }, (_, i) => i);
  const loss = step.map((i) => 2.6 * Math.exp(-i / 1400) + 0.12 + (random() - 0.5) * 0.08 * Math.exp(-i / 3000));
  const accuracy = step.map((i) => 0.95 / (1 + Math.exp(-(i - 600) / 160)) + 0.03 + (random() - 0.5) * 0.02);
  const attention = step.slice(0, 48 * 48).map((i) => {
    const q = Math.floor(i / 48), k = i % 48;
    return i === 0 ? 1 : k > q ? 0 : k === q ? 0.35 + 0.1 * random() : 0.02 * random();
  });
  return [
    panelData('curves', 'series', [columnSlot('x', 'metrics.step', 'BIGINT', step),
      columnSlot('y', 'metrics.loss', 'DOUBLE', loss), columnSlot('y', 'metrics.accuracy', 'DOUBLE', accuracy, 1)]),
    panelData('attention', 'heatmap', [tensorSlot('values', 'attn', f32(attention, [48, 48]))]),
    panelData('rows', 'table', [tableSlot('metrics', [{ name: 'step', type: 'BIGINT' }, { name: 'loss', type: 'DOUBLE' }],
      step.slice(0, rowCount).map((i) => [i, loss[i]]))], { generation }),
  ];
}

function mockDashboard(): MockApp {
  return { snapshots: { 'run42-dashboard': snapshot('run42-dashboard', DASHBOARD, {
    frame: { panels: dashboardPanels() },
  }) }, requests: [] };
}

function noErrors(page: Page): string[] {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
  return errors;
}

test.describe('WebGPU Instrument Page', () => {
  test.beforeEach(({}, info) => test.skip(info.project.name !== 'swiftshader', 'the production page uses the software WebGPU adapter here'));

  test('the dashboard draws its split, titles, data, and palette on one canvas', async ({ page }, info) => {
    const errors = noErrors(page);
    await mockApp(page, mockDashboard());
    await page.setViewportSize({ width: 1440, height: 900 });
    await openBlueprint(page, 'run42-dashboard');
    const s = await settled(page, 3);
    expect(s).toMatchObject({ title: 'Run 42', status: 'connected', instrument: 'run42-dashboard', panelCount: 3, sourceCount: 2 });
    await expect(page).toHaveTitle('Run 42 · Caliper Web');
    await expect(page.locator(PAGE_CANVAS)).toHaveCount(1);
    expect(shownPanels(s).map((p) => [p.id, p.title, p.info])).toEqual([
      ['curves', 'Loss and accuracy', '4,000 steps  2 lines'],
      ['attention', 'Mean attention of layer 0', '48×48  0 … 1'],
      ['rows', 'run42_metrics', '1,000 of 4,000 rows'],
    ]);
    const [left, top, w, h] = s.page.area;
    const split = Math.round((h - 1) * 0.65);
    expect(s.page.layout.map((p: Json) => p.rect)).toEqual([
      { x: 0, y: 0, w: 720, h: split }, { x: 721, y: 0, w: 719, h: split },
      { x: 0, y: split + 1, w, h: h - split - 1 },
    ]);
    const px = await canvasPixels(page);
    expect(px.at(left + 720, top + 250).slice(0, 3)).toEqual([...TOKENS.rule]);
    expect(px.at(left + 300, top + split).slice(0, 3)).toEqual([...TOKENS.rule]);
    expect(px.at(left + 400, top + 3).slice(0, 3)).toEqual([...TOKENS.plate]);
    const [series, heat] = shownPanels(s);
    expect(countColor(px, [252, 253, 191], heat.contentRect, 6)).toBeGreaterThan(20);
    expect(countColor(px, [0, 0, 4], heat.contentRect, 6)).toBeGreaterThan(500);
    for (const color of HOUSE_PIGMENTS.slice(0, 2))
      expect(countColor(px, color, series.contentRect)).toBeGreaterThan(500);
    await page.screenshot({ path: shotPath(info, 'blueprint-dashboard-1440x900') });
    expect(errors).toEqual([]);
  });

  test('the page sends the viewer token and keeps the snapshot versions it has', async ({ page }) => {
    const instrument = 'run42-dashboard';
    let frameVersion = 'f1';
    let panels = dashboardPanels();
    const mock: MockApp = { snapshots: { [instrument]: (args) => snapshot(instrument, DASHBOARD, {
      ...(args.known_blueprint === 'b1' ? { blueprint: undefined } : {}),
      frame_version: frameVersion,
      frame: args.known_frame === frameVersion ? undefined : { panels },
    }) }, requests: [] };
    await mockApp(page, mock);
    await openBlueprint(page, instrument);
    await settled(page, 3);
    const reads = () => mock.requests.filter((r) => r.name === 'page.snapshot');
    await expect.poll(() => reads().some((r) => r.args.known_blueprint === 'b1' && r.args.known_frame === 'f1')).toBe(true);
    expect(reads()[0].args).toEqual({ instrument });
    for (const r of reads()) {
      expect(r.headers.authorization).toBe(`Bearer ${TOKEN}`);
      expect(r.headers['x-caliper-origin']).toBe('viewer');
      expect(r.args.instrument).toBe(instrument);
    }
    const assets = mock.requests.filter((r) => r.name.startsWith('GET '));
    expect(assets.map((r) => r.name).sort()).toEqual(VIEWS_FILES.map((file) => `GET ${file}`).sort());
    expect(assets.every((r) => r.args.token === TOKEN)).toBe(true);
    expect(mock.requests.every((r) => r.name === 'page.snapshot' || r.name.startsWith('GET '))).toBe(true);
    panels = dashboardPanels(10, 2);
    frameVersion = 'f2';
    await expect.poll(async () => (await pageState(page)).page.panels.rows.info).toBe('10 rows');
    await expect.poll(() => reads().some((r) => r.args.known_blueprint === 'b1' && r.args.known_frame === 'f2')).toBe(true);
  });

  test('the stock primitives draw from snapshot slots and switch tabs', async ({ page }, info) => {
    const errors = noErrors(page);
    const { blueprint, panels } = everyPrimitive();
    await mockApp(page, { snapshots: { every: snapshot('every', blueprint, { frame: { panels } }) }, requests: [] });
    await page.setViewportSize({ width: 1440, height: 900 });
    await openBlueprint(page, 'every');
    let s = await settled(page, 4);
    let tab = s.page.tabs[0];
    expect(s.page.tabs).toHaveLength(1);
    expect(tab).toMatchObject({ path: '', labels: ['Tensors', 'Tables'], active: 0 });
    expect(shownPanels(s).map((p) => [p.id, p.title, p.info, p.state])).toEqual([
      ['s', 'acts', '300 steps  last 4', null],
      ['h', 'acts', '32 bins  -4 … 4  n 300', null],
      ['p2', 'loss by step', '500 points  2-D  4 classes', null],
      ['p3', 'embedding', '400 points  3-D', null],
    ]);
    await page.screenshot({ path: shotPath(info, 'blueprint-every-tab0') });
    await clickCanvas(page, { ...tab.bar, x: tab.bar.x + 98, w: 2 });
    await expect.poll(async () => (await pageState(page)).page.tabs[0].active).toBe(1);
    s = await settled(page, 4);
    expect(shownPanels(s).map((p) => [p.id, p.title, p.state ?? p.info])).toEqual([
      ['im', 'sample_png', '24×32 RGB'],
      ['t', 'run42_metrics', '40 rows'],
      ['x', 'Last loss', ''],
      ['off', 'run/attn', 'Source offline'],
    ]);
    const im = s.page.panels.im.contentRect;
    expect(countColor(await canvasPixels(page), [0, 0, 128], im, 3)).toBeGreaterThan(10);
    await page.screenshot({ path: shotPath(info, 'blueprint-every-tab1') });
    expect(errors).toEqual([]);
  });

  test('offline, empty, mismatch and query states draw in place of data', async ({ page }) => {
    const blueprint = {
      caliper_blueprint: 4,
      source: [{ id: 'live', catalog: 'live:run/attn' }, { id: 'q', sql: 'SELECT step FROM run42_metrics WHERE step > 9' },
        { id: 'w', catalog: 'tensor:attn_weights' }, { id: 'd', from: 'w' }],
      panel: [
        { id: 'a', primitive: 'heatmap', bind: { values: 'live' } },
        { id: 'b', primitive: 'histogram', bind: { values: 'q.step' } },
        { id: 'c', primitive: 'heatmap', bind: { values: 'd' } },
        { id: 'e', primitive: 'table', bind: { rows: 'q' } },
      ],
    };
    const panels = [
      panelData('a', 'heatmap', [], { error: { code: 'resolve.unavailable', message: '', where: 'live' } }),
      panelData('b', 'histogram', [columnSlot('values', 'q.step', 'BIGINT', [])]),
      panelData('c', 'heatmap', [tensorSlot('values', 'd', f32([1, 2, 3]))]),
      panelData('e', 'table', [], { error: { code: 'resolve.query_failed', message: '', where: 'q' } }),
    ];
    await mockApp(page, { snapshots: { st: snapshot('st', blueprint, { frame: { panels } }) }, requests: [] });
    await openBlueprint(page, 'st');
    const s = await settled(page, 4);
    const heights = s.page.layout.map((leaf: Json) => leaf.rect.h);
    expect(heights.reduce((a: number, b: number) => a + b, 0) + 3).toBe(s.page.area[3]);
    expect(Math.max(...heights) - Math.min(...heights)).toBeLessThanOrEqual(1);
    expect(shownPanels(s).map((p) => [p.title, p.state])).toEqual([
      ['run/attn', 'Source offline'], ['step', 'No data'], ['d', 'Mismatched data'], ['run42_metrics', 'Query error'],
    ]);
    await openBlueprint(page, 'gone');
    await expect(page.getByRole('heading', { name: 'Missing instrument' })).toBeVisible();
    expect(shownPanels(await pageState(page))).toEqual([]);
    await expect(page.locator('#status')).toHaveText('connected');
  });

  test('Lock Layout and panel close operate locally on the canvas', async ({ page }) => {
    const errors = noErrors(page);
    const blueprint = {
      caliper_blueprint: 4,
      instrument: { title: 'Locked View', layout_locked: false },
      panel: [
        { id: 'fixed', primitive: 'text', title: 'Fixed', closable: false, options: { text: 'Cannot close' } },
        { id: 'temp', primitive: 'text', title: 'Temporary', options: { text: 'Can close' } },
      ],
      control: [{ id: 'gain', kind: 'slider', title: 'Gain', closable: false, bind: 'value', options: { min: 0, max: 1 } }],
      layout: { split: 'vertical', children: [{ split: 'horizontal', children: ['fixed', 'temp'] }, 'gain'] },
    };
    let title = blueprint.instrument.title;
    let version = 'b1';
    let frameVersion = 'f1';
    const panels = [panelData('fixed', 'text'), panelData('temp', 'text')];
    const app: MockApp = { snapshots: { 'locked-view': (args) => snapshot('locked-view', {
      ...blueprint, instrument: { ...blueprint.instrument, title },
    }, {
      blueprint_version: version, frame_version: frameVersion,
      ...(args.known_blueprint === version ? { blueprint: undefined } : {}),
      frame: args.known_frame === frameVersion && args.known_blueprint === version ? undefined : { panels },
    }) }, requests: [] };
    await mockApp(page, app);
    await page.setViewportSize({ width: 1200, height: 700 });
    await openBlueprint(page, 'locked-view');
    const s = await settled(page, 2);
    expect(s.layoutLocked).toBe(false);
    expect(s.page.panels.fixed).toMatchObject({ closable: false });
    expect(s.page.panels.temp.closable).toBe(true);
    expect(s.page.panels.fixed.closeButton).toBeUndefined();
    expect(s.page.panels.temp.closeButton).toBeDefined();
    expect(s.page.controls.gain.closable).toBe(false);

    const close = (id: string, action: 'closePanel' | 'closeControl') =>
      page.evaluate(([id, action]) => (window as any).caliperBlueprint[action](id), [id, action]);
    expect(await close('fixed', 'closePanel')).toMatchObject({ ok: false, error: { code: 'panel.not_closable' } });
    expect(await close('gain', 'closeControl')).toMatchObject({ ok: false, error: { code: 'control.not_closable' } });
    await clickCanvas(page, s.page.layoutLockButton);
    await expect.poll(async () => (await pageState(page)).layoutLocked).toBe(true);
    await expect.poll(async () => (await pageState(page)).page.panels.temp.closable).toBe(false);
    await expect.poll(async () => (await pageState(page)).page.panels.temp.closeButton).toBeUndefined();
    expect(await close('temp', 'closePanel')).toMatchObject({ ok: false, error: { code: 'layout.locked' } });

    frameVersion = 'f2';
    await expect.poll(async () => (await pageState(page)).page.frameVersion).toBe('f2');
    expect((await pageState(page)).layoutLocked).toBe(true);
    await clickCanvas(page, s.page.layoutLockButton);
    await expect.poll(async () => (await pageState(page)).layoutLocked).toBe(false);
    await expect.poll(async () => (await pageState(page)).page.panels.temp.closeButton).toBeDefined();
    await clickCanvas(page, (await pageState(page)).page.panels.temp.closeButton);
    await expect.poll(async () => shownPanels(await pageState(page)).map((p) => p.id)).toEqual(['fixed']);
    frameVersion = 'f3';
    await expect.poll(async () => (await pageState(page)).page.frameVersion).toBe('f3');
    expect(shownPanels(await pageState(page)).map((p) => p.id)).toEqual(['fixed']);

    await clickCanvas(page, s.page.layoutLockButton);
    await expect.poll(async () => (await pageState(page)).layoutLocked).toBe(true);
    title = 'Updated View';
    version = 'b2';
    await expect.poll(async () => shownPanels(await pageState(page)).map((p) => p.id)).toEqual(['fixed', 'temp']);
    await expect(page).toHaveTitle('Updated View · Caliper Web');
    expect((await pageState(page)).layoutLocked).toBe(false);
    expect(app.requests.every((r) => r.name === 'page.snapshot' || r.name.startsWith('GET '))).toBe(true);
    expect(errors).toEqual([]);
  });

  for (const [title, fault] of [
    ['a WebGPU frame failure stops the page until the viewer reloads', 'submit'],
    ['WebGPU device loss stops the page until the session reloads', 'device'],
  ] as const) {
    test(title, async ({ page }) => {
      test.setTimeout(0);
      const instrument = 'stopped-view';
      const blueprint = {
        caliper_blueprint: 4,
        instrument: { title: 'Stopped View Fixture' },
        panel: [{ id: 'message', primitive: 'text', options: { text: 'Frame before the failure' } }],
        layout: 'message',
      };
      const frame = { panels: [panelData('message', 'text')] };
      let answer = snapshot(instrument, blueprint, { frame });
      const app: MockApp = { snapshots: { [instrument]: answer }, requests: [] };
      const consoleMessages: { type: string; text: string }[] = [];
      page.on('console', (message) => consoleMessages.push({ type: message.type(), text: message.text() }));
      let navigations = 0;
      page.on('framenavigated', (frame) => { if (frame === page.mainFrame()) navigations++; });
      await mockApp(page, app);

      const launchCode = 'stopped-view-launch-code';
      const sessionToken = 'stopped-view-session-token';
      const cleanUrl = `${ORIGIN}/v0/blueprint?instrument=${instrument}`;
      const sessionRequests: string[] = [];
      type DeviceProbe = typeof window & { fixtureGpuDevices: GPUDevice[] };
      if (fault === 'device') {
        await page.addInitScript(() => {
          const devices: GPUDevice[] = [];
          (window as DeviceProbe).fixtureGpuDevices = devices;
          const requestDevice = GPUAdapter.prototype.requestDevice;
          GPUAdapter.prototype.requestDevice = async function (this: GPUAdapter, descriptor?: GPUDeviceDescriptor) {
            const device = await requestDevice.call(this, descriptor);
            devices.push(device);
            return device;
          };
        });
        await page.route(`${ORIGIN}/v0/session`, async (route) => {
          const req = route.request();
          sessionRequests.push(req.method());
          if (req.method() === 'POST' && sessionRequests.length === 1 && req.headers().authorization === `Bearer ${launchCode}`) {
            return route.fulfill({ json: { token: sessionToken, asset_token: TOKEN } });
          }
          return route.fulfill({ status: req.method() === 'DELETE' ? 204 : 401 });
        });
        await page.route(`${ORIGIN}/v0/commands/page.snapshot`, async (route) => {
          const req = route.request();
          const args = req.postDataJSON() as Json;
          const headers = req.headers();
          app.requests.push({ name: 'page.snapshot', args, headers });
          if (req.method() !== 'POST' || sessionRequests.length !== 1 || args.instrument !== undefined ||
              headers.authorization !== `Bearer ${sessionToken}` || headers['x-caliper-origin'] !== 'ui') {
            return route.fulfill({ status: 401 });
          }
          return route.fulfill({ json: answer });
        });
        await page.goto(`${cleanUrl}&token=${launchCode}`);
      } else {
        await openBlueprint(page, instrument);
      }

      type ViewProbe = typeof window & {
        caliperStats: { page?: string; error?: string };
        caliperBlueprint: { refresh: () => Promise<void> };
      };
      const canvas = page.locator(PAGE_CANVAS);
      const stats = () => page.evaluate(() => (window as ViewProbe).caliperStats);
      const waitForDraw = async (frameVersion: string) => {
        const draw = await page.waitForFunction((version) => {
          const heading = document.querySelector('#notice:not([hidden]) #heading')?.textContent;
          if (heading === 'Access refused') throw new Error(heading);
          const stats = (window as ViewProbe).caliperStats;
          if (!stats?.page || stats.error !== '') return false;
          const frame = JSON.parse(stats.page) as Json;
          return frame.blueprintVersion === 'b1' && frame.frameVersion === version && !frame.covered &&
            frame.panels?.message?.prepared && !(document.querySelector('#drawing') as HTMLElement).inert;
        }, frameVersion, { timeout: 0 });
        await draw.dispose();
      };
      await waitForDraw('f1');
      expect(await canvas.isVisible()).toBe(true);
      const initialNavigations = navigations;

      const submitFailure = 'Test WebGPU submission failure';
      if (fault === 'device') {
        expect(page.url()).toBe(cleanUrl);
        expect(sessionRequests).toEqual(['POST']);
        const loss = await page.evaluate(async () => {
          const devices = (window as DeviceProbe).fixtureGpuDevices;
          if (devices.length !== 1) throw new Error('Expected the initial renderer device');
          const [device] = devices;
          device.destroy();
          return (await device.lost).reason;
        });
        expect(loss).toBe('destroyed');
      } else {
        await page.evaluate((message) => {
          const submit = GPUQueue.prototype.submit;
          GPUQueue.prototype.submit = function () {
            GPUQueue.prototype.submit = submit;
            throw new Error(message);
          };
        }, submitFailure);
      }

      const notice = page.locator('#notice');
      await notice.getByRole('heading', { name: 'View Stopped', exact: true }).waitFor({ timeout: 0 });
      expect(await notice.locator('#detail').textContent()).toBe(
        "The browser stopped this page's drawing after a graphics error. Reload the page to draw it again.",
      );
      expect(await canvas.isVisible()).toBe(false);
      expect(await page.getByRole('button').count()).toBe(1);
      const reload = notice.getByRole('button', { name: 'Reload', exact: true });
      expect(await reload.isEnabled()).toBe(true);
      const stopped = await stats();
      const error = stopped.error ?? '';
      if (fault === 'device') expect(error).toMatch(/^WebGPU device lost \(\d+\): /);
      else expect(error).toBe(submitFailure);
      expect(await notice.textContent()).not.toContain(error);

      const stoppedRequests = (await pageState(page)).requests;
      const readCount = () => app.requests.filter((r) => r.name === 'page.snapshot').length;
      const stoppedReads = readCount();
      // A stopped view refuses a refresh and keeps its last published draw.
      await page.evaluate(() => (window as ViewProbe).caliperBlueprint.refresh());
      expect(navigations).toBe(initialNavigations);
      expect((await pageState(page)).requests).toBe(stoppedRequests);
      expect(readCount()).toBe(stoppedReads);
      expect(await stats()).toMatchObject({ error, page: stopped.page });
      expect(consoleMessages.filter((m) => m.type === 'error' && m.text.includes(error))).toEqual([
        { type: 'error', text: `[caliper-views] ${error}` },
      ]);

      if (fault === 'device') {
        expect(await canvas.count()).toBe(0);
        expect(await page.evaluate(() => (window as DeviceProbe).fixtureGpuDevices.length)).toBe(1);
        answer = snapshot(instrument, blueprint, { frame_version: 'f2', frame });
        await reload.click({ timeout: 0 });
      } else {
        await Promise.all([
          page.waitForEvent('framenavigated', { predicate: (frame) => frame === page.mainFrame(), timeout: 0 }),
          reload.click({ timeout: 0 }),
        ]);
      }

      await waitForDraw(fault === 'device' ? 'f2' : 'f1');
      const resumed = await pageState(page);
      expect(await canvas.count()).toBe(1);
      expect(await canvas.isVisible()).toBe(true);
      expect(await notice.isHidden()).toBe(true);
      expect(resumed).toMatchObject({ instrument, status: 'connected', state: null });
      expect(readCount()).toBeGreaterThan(stoppedReads);
      expect((await stats()).error).toBe('');
      if (fault === 'device') {
        expect(page.url()).toBe(cleanUrl);
        expect(navigations).toBe(initialNavigations);
        expect(sessionRequests).toEqual(['POST']);
        expect(await page.evaluate(() => (window as DeviceProbe).fixtureGpuDevices.length)).toBe(2);
      } else {
        expect(navigations).toBe(initialNavigations + 1);
      }
      const credentials = [TOKEN, launchCode, sessionToken];
      expect(consoleMessages.some((m) => credentials.some((token) => m.text.includes(token)))).toBe(false);
    });
  }

  test('a blueprint edit clears a retired notice and keeps the current notices', async ({ page }) => {
    test.setTimeout(0);
    const instrument = 'stroke-evidence';
    const blueprint = {
      caliper_blueprint: 4,
      instrument: { title: 'Stroke Evidence' },
      panel: [
        { id: 'draw_pad', primitive: 'ui', title: 'Digit Canvas' },
        { id: 'evidence', primitive: 'ui', title: 'Stroke Evidence' },
      ],
      layout: { split: 'vertical', children: ['draw_pad', 'evidence'] },
    };
    const sibling = { command: 'run.pause', code: 'run.busy', message: 'Pause unavailable.', where: '' };
    const frame = {
      run: 'mnist-run', panels: [panelData('draw_pad', 'ui'), panelData('evidence', 'ui')],
      notices: { draw_pad: { command: 'run.eval', code: 'interpret.refused', message: 'Reply unavailable.', where: '' },
        evidence: sibling },
    };
    let answer = snapshot(instrument, blueprint, { frame });
    await mockApp(page, { snapshots: { [instrument]: (args) => {
      const result = answer.result;
      return { ...answer, result: { ...result,
        blueprint: args.known_blueprint === result.blueprint_version ? undefined : result.blueprint,
        frame: args.known_frame === result.frame_version ? undefined : result.frame,
      } };
    } }, requests: [] });
    await openBlueprint(page, instrument);

    const expectNotices = async (digitCanvas: string, evidence: string) => {
      const draw = await page.waitForFunction(([blueprintVersion, frameVersion]) => {
        const stats = (window as unknown as { caliperStats?: { page?: string; error?: string } }).caliperStats;
        if (stats?.error) throw new Error(stats.error);
        if (!stats?.page) return false;
        const state = JSON.parse(stats.page) as Json;
        if (state.blueprintVersion !== blueprintVersion || state.frameVersion !== frameVersion) return false;
        return [state.panels.draw_pad.notice, state.panels.evidence.notice];
      }, [answer.result.blueprint_version, answer.result.frame_version], { timeout: 0 });
      try {
        expect(await draw.jsonValue()).toEqual([digitCanvas, evidence]);
      } finally {
        await draw.dispose();
      }
    };
    const penNotice = 'run.eval was refused  Reply unavailable.';
    const siblingNotice = 'run.pause was refused  Pause unavailable.';
    await expectNotices(penNotice, siblingNotice);

    answer = snapshot(instrument, blueprint, { blueprint_version: 'b2', frame: undefined,
      blueprint: { text: JSON.stringify(blueprint), pieces: [{ name: 'digit_draw_pad', version: 6, manifest: '', files: {},
        error: { code: 'piece.hash_mismatch', message: 'The workspace piece changed.', where: '' } }] },
    });
    await expectNotices(penNotice, siblingNotice);

    const edited = { ...blueprint, instrument: { title: 'Stroke Evidence Edit' } };
    const editFrame = { ...frame, notices: { evidence: sibling } };
    answer = snapshot(instrument, edited, { blueprint_version: 'b3', frame_version: 'f2', frame: editFrame });
    await expectNotices('', siblingNotice);

    const nextRun = { ...editFrame, run: 'next-mnist-run' };
    answer = snapshot(instrument, edited, { blueprint_version: 'b3', frame_version: 'f3', frame: nextRun });
    await expectNotices('', siblingNotice);

    const different = { ...sibling, command: 'run.stop', message: 'Stop unavailable.' };
    answer = snapshot(instrument, edited, { blueprint_version: 'b3', frame_version: 'f4',
      frame: { ...nextRun, run: 'third-mnist-run', notices: { evidence: different } },
    });
    await expectNotices('', 'run.stop was refused  Stop unavailable.');

    answer = snapshot(instrument, edited, { blueprint_version: 'b3', frame_version: 'f5',
      open_in_app: false, frame: { panels: frame.panels },
    });
    await expectNotices('', '');
    expect((await pageState(page)).notOpen).toBe(true);
  });

  test('panel progress draws a determinate bar, shows an error, and clears', async ({ page }) => {
    const errors = noErrors(page);
    const blueprint = {
      caliper_blueprint: 4,
      instrument: { title: 'Circuit Trace' },
      panel: [{ id: 'graph', primitive: 'text', title: 'Attribution Graph', options: { text: 'The trace is not available.' } }],
      control: [{ id: 'trace_status', kind: 'button', title: 'Pause', bind: 'run:pause' }],
      layout: { split: 'vertical', children: ['trace_status', 'graph'] },
    };
    const tracing = { state: 'tracing', stage: 'attribution', label: 'Attribution batches (10/20)',
      done: 10, total: 20, elapsed_s: 3.5, error: null };
    let progress: Json | null = null;
    let version = 'f1';
    const panels = [panelData('graph', 'text')];
    await mockApp(page, { snapshots: { prog: (args) => snapshot('prog', blueprint, {
      ...(args.known_blueprint === 'b1' ? { blueprint: undefined } : {}),
      frame_version: version, frame: args.known_frame === version ? undefined : { panels, progress },
    }) }, requests: [] });
    await page.setViewportSize({ width: 960, height: 600 });
    await openBlueprint(page, 'prog');
    const s = await settled(page, 1);
    const region = s.page.panels.graph.contentRect;
    progress = { ...tracing, panels: { graph: tracing } };
    version = 'f2';
    await expect.poll(async () => (await pageState(page)).page.progress?.panels.graph).toMatchObject({
      label: tracing.label, done: 10, total: 20,
    });
    await expect.poll(async () => countColor(await canvasPixels(page), TOKENS.bronze, region, 4)).toBeGreaterThan(150);

    const failed = { state: 'error', stage: 'error', label: 'Error', elapsed_s: 4.1, error: 'Trace ran out of memory' };
    progress = { ...failed, panels: { graph: failed } };
    version = 'f3';
    await expect.poll(async () => (await pageState(page)).page.progress?.panels.graph).toMatchObject(failed);
    const errorBar = [255, 102, 77];
    await expect.poll(async () => countColor(await canvasPixels(page), errorBar, region, 4)).toBeGreaterThan(150);

    progress = null;
    version = 'f4';
    await expect.poll(async () => (await pageState(page)).page.progress).toBeNull();
    await expect.poll(async () => countColor(await canvasPixels(page), errorBar, region, 4)).toBe(0);
    expect(errors).toEqual([]);
  });

  test('the Grand Tour opens without app data on the shared canvas', async ({ page }) => {
    const recorded = JSON.parse(fs.readFileSync(path.join(REPO, 'tests/draw_parity/session/grand_tour.json'), 'utf8')).result;
    const panels = recorded.frame.panels.map((p: Json) => panelData(p.panel, p.primitive, [], {
      sources: p.sources.map(({ step, ...source }: Json) => ({ ...source, state: 'unavailable' })),
    }));
    await mockApp(page, { snapshots: { 'grand-tour': snapshot('grand-tour', recorded.blueprint.text, {
      blueprint: recorded.blueprint, frame: { panels },
    }) }, requests: [] });
    await openBlueprint(page, 'grand-tour');
    await expect(page).toHaveTitle('Grand Tour · Caliper Web');
    await expect(page.locator(PAGE_CANVAS)).toHaveCount(1);
    await expect.poll(async () => (await pageState(page)).page.layout?.map((leaf: Json) => [leaf.id, leaf.control])).toEqual([
      ['class_projection', false], ['digit_inspector', false], ['step_transport', true], ['run_pause_btn', true],
    ]);
    const s = await pageState(page);
    for (const id of ['class_projection', 'digit_inspector']) {
      expect(s.page.uiPieces[id]?.widgetsDrawn ?? 0).toBe(0);
    }
  });
});

function everyPrimitive(): { blueprint: Json; panels: Json[] } {
  const blueprint = {
    caliper_blueprint: 4,
    instrument: { title: 'Every primitive' },
    source: [
      { id: 'acts', catalog: 'tensor:acts' }, { id: 'img', catalog: 'tensor:sample_png' },
      { id: 'cloud', catalog: 'tensor:embedding' }, { id: 'labels', catalog: 'tensor:embedding_labels' },
      { id: 'm', catalog: 'table:run42_metrics' }, { id: 'live', catalog: 'live:run/attn' },
    ],
    panel: [
      { id: 's', primitive: 'series', bind: { y: 'acts' }, options: { y_label: 'norm' } },
      { id: 'h', primitive: 'histogram', bind: { values: 'acts' }, options: { bins: 32, y_log: true, range: [-4, 4] } },
      { id: 'p2', primitive: 'points', bind: { x: 'm.step', y: 'm.loss', color: 'm.label' } },
      { id: 'p3', primitive: 'points', bind: { positions: 'cloud', color: 'labels' } },
      { id: 'im', primitive: 'image', bind: { values: 'img' } },
      { id: 't', primitive: 'table', bind: { rows: 'm' } },
      { id: 'x', primitive: 'text', title: 'Last loss', bind: { value: 'm.loss' }, options: { text: 'Loss' } },
      { id: 'off', primitive: 'heatmap', bind: { values: 'live' } },
    ],
    layout: { tabs: [
      { split: 'horizontal', title: 'Tensors', children: ['s', 'h', { split: 'vertical', children: ['p2', 'p3'] }] },
      { split: 'horizontal', title: 'Tables', children: ['im', 't', { split: 'vertical', children: ['x', 'off'] }] },
    ] },
  };
  const random = rng(7);
  const acts = Array.from({ length: 300 }, (_, i) => i === 299 ? 4 : 1 + Math.sin(i / 20) * 0.5 + random() * 0.1);
  const step = Array.from({ length: 500 }, (_, i) => i);
  const loss = step.map((i) => Math.cos(i / 40) + random() * 0.2);
  const labels = step.slice(0, 400).map((i) => i % 3);
  const cloud = labels.flatMap((k) => [k * 3 + random(), k * 2 + random(), -k + random()]);
  const image = Buffer.alloc(24 * 32 * 3);
  for (let y = 0; y < 24; y++) for (let x = 0; x < 32; x++) {
    image.set([x * 8, y * 10, 128], (y * 32 + x) * 3);
  }
  const rows = step.slice(0, 40).map((i) => [i, 1 / (i + 1), i % 4, `run-${i}`]);
  return { blueprint, panels: [
    panelData('s', 'series', [tensorSlot('y', 'acts', f32(acts))]),
    panelData('h', 'histogram', [tensorSlot('values', 'acts', f32(acts))]),
    panelData('p2', 'points', [columnSlot('x', 'm.step', 'BIGINT', step),
      columnSlot('y', 'm.loss', 'DOUBLE', loss), columnSlot('color', 'm.label', 'INTEGER', step.map((i) => i % 4))]),
    panelData('p3', 'points', [tensorSlot('positions', 'cloud', f32(cloud, [400, 3])), tensorSlot('color', 'labels', f32(labels))]),
    panelData('im', 'image', [tensorSlot('values', 'img', { dtype: 'u8', shape: [24, 32, 3], base64: image.toString('base64') })]),
    panelData('t', 'table', [tableSlot('m', [{ name: 'step', type: 'BIGINT' }, { name: 'loss', type: 'DOUBLE' },
      { name: 'label', type: 'INTEGER' }, { name: 'run', type: 'VARCHAR' }], rows)]),
    panelData('x', 'text', [columnSlot('value', 'm.loss', 'DOUBLE', [0.0123456])]),
    panelData('off', 'heatmap', [], { error: { code: 'resolve.unavailable', message: 'No live session is attached.', where: 'live' } }),
  ] };
}

test.describe('HTML Page States', () => {
  test.beforeEach(({}, info) => test.skip(info.project.name !== 'canvas2d', 'HTML list and notices work with WebGPU disabled'));

  test('without an instrument the page lists the saved instruments as links', async ({ page }) => {
    const app: MockApp = { snapshots: {}, instruments: { 'run42-dashboard': 'Run 42', every: 'Every primitive' }, requests: [] };
    await mockApp(page, app);
    await page.goto(`${ORIGIN}/v0/blueprint?token=${TOKEN}`);
    const links = page.locator('#list a');
    await expect(links).toHaveCount(2);
    await expect(links.nth(0)).toHaveText('Run 42');
    await expect(links.nth(0)).toHaveAttribute('href', `${ORIGIN}/v0/blueprint?token=${TOKEN}&instrument=run42-dashboard`);
    await expect(page.locator(PAGE_CANVAS)).toHaveCount(0);
    expect(app.requests.map((r) => r.name)).toEqual(['instrument.list']);
  });

  test('a refused token draws nothing of the instrument', async ({ page }) => {
    await mockApp(page, mockDashboard());
    await page.goto(`${ORIGIN}/v0/blueprint?token=nope&instrument=run42-dashboard`);
    await expect(page.getByRole('heading', { name: 'Access refused' })).toBeVisible();
    await expect(page.locator(PAGE_CANVAS)).toHaveCount(0);
  });

  test('a browser without WebGPU shows the fallback plate', async ({ page }) => {
    const app = mockDashboard();
    await mockApp(page, app);
    await openBlueprint(page, 'run42-dashboard');
    await expect(page.getByRole('heading', { name: 'WebGPU unavailable' })).toBeVisible();
    await expect(page.locator('#detail')).toContainText('Chrome or Edge');
    await expect(page.locator('#status')).toBeHidden();
    await expect(page.locator(PAGE_CANVAS)).toHaveCount(0);
    expect(app.requests.map((r) => r.name)).toEqual(['page.snapshot']);
  });
});
