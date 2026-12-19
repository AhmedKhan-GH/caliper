// The product page follows the app session through complete replacement frames.
import { expect, test, type Page } from '@playwright/test';
import { mockApp, openBlueprint, pageState, panelData, snapshot, type Json, type MockApp } from './blueprint-mock.js';
import { shotPath } from './util.js';

const instrument = 'class_separation';
const blueprint = {
  caliper_blueprint: 4,
  instrument: { title: 'Class Separation' },
  panel: [
    { id: 'first', primitive: 'text', title: 'First', options: { text: 'One' } },
    { id: 'second', primitive: 'text', title: 'Second', options: { text: 'Two' } },
  ],
};
const panels = [panelData('first', 'text'), panelData('second', 'text')];
const frame = (id: string, version: string, workspace: string, fields: Json = {}) =>
  snapshot(id, blueprint, {
    frame_version: version,
    frame: { panels, run: 'same-run', workspace_generation: workspace, ...fields },
  });

async function waitForDraw(page: Page, version: string, covered: boolean) {
  await page.waitForFunction(([wanted, cover]) => {
    const state = (window as any).caliperBlueprint?.debugState();
    return state?.page.frameVersion === wanted && state.page.covered === cover &&
      (document.querySelector('#drawing') as HTMLElement).inert === cover;
  }, [version, covered], { timeout: 0 });
}

test.describe('Browser Display Transitions', () => {
  test.beforeEach(({}, info) => test.skip(info.project.name !== 'swiftshader', 'requires the WebGPU module'));
  test.describe.configure({ timeout: 0 });

  test('the app session covers an incomplete tab and a same-name workspace replacement', async ({ page }, info) => {
    const paused = { state: 'paused', shaders: null };
    let answer = frame(instrument, 'first', 'a', { load: paused });
    const mock: MockApp = { session: true, snapshots: { '': () => answer }, requests: [] };
    await mockApp(page, mock);
    await openBlueprint(page, instrument);
    await waitForDraw(page, 'first', false);
    const canvas = await page.locator('#canvas').elementHandle();

    answer = frame('digit_occlusion', 'tab', 'a', { panels: panels.slice(0, 1), load: paused });
    await waitForDraw(page, 'first', true);
    expect((await pageState(page)).instrument).toBe(instrument);
    await page.screenshot({ path: shotPath(info, 'tab-replacement-cover'), timeout: 0 });
    answer = frame('digit_occlusion', 'tab', 'a', { load: paused });
    await waitForDraw(page, 'tab', false);
    expect((await pageState(page)).instrument).toBe('digit_occlusion');
    expect((await pageState(page)).page.run).toBe('same-run');
    expect((await pageState(page)).page.loadState).toBe('paused');

    // When the ordinary open produces no new selection, the old run can draw again.
    answer = frame(instrument, 'unavailable-tab', 'a', { panels: panels.slice(0, 1), load: paused });
    await waitForDraw(page, 'tab', true);
    answer = frame('digit_occlusion', 'resumed-tab', 'a', { load: paused });
    await waitForDraw(page, 'resumed-tab', false);

    await page.evaluate(() => (window as any).caliperBlueprint.setLayoutLocked(true));
    expect((await pageState(page)).layoutLocked).toBe(true);
    const pending = panelData('second', 'text', [], {
      sources: [{ source: 'live:probe', slot: 'text', state: 'pending', on_demand: false }],
    });
    answer = frame('digit_occlusion', 'workspace-wait', 'b', { panels: [panels[0], pending] });
    await waitForDraw(page, 'resumed-tab', true);
    expect((await pageState(page)).workspaceGeneration).toBe('a');
    expect((await pageState(page)).layoutLocked).toBe(true);
    await page.screenshot({ path: shotPath(info, 'workspace-replacement-cover'), timeout: 0 });
    answer = frame('digit_occlusion', 'workspace', 'b');
    await waitForDraw(page, 'workspace', false);
    expect((await pageState(page)).workspaceGeneration).toBe('b');
    expect((await pageState(page)).layoutLocked).toBe(false);
    expect(await canvas?.evaluate((element) => element === document.querySelector('#canvas'))).toBe(true);
    expect(mock.requests.filter((r) => !r.name.startsWith('GET ')).every((r) =>
      r.name === 'page.snapshot' && r.args.instrument === undefined && r.headers['x-caliper-origin'] === 'ui')).toBe(true);
    await page.screenshot({ path: shotPath(info, 'workspace-replacement-drawn'), timeout: 0 });
  });

  test('stale Run Again replies keep the cover, and a terminal outcome releases it', async ({ page }) => {
    const runFrame = (version: string, run: string, state: string) =>
      frame(instrument, version, 'a', { run, load: { state, shaders: null } });
    let answer = runFrame('original', 'old', 'finished');
    await mockApp(page, { session: true, snapshots: { '': () => answer }, requests: [] });
    await openBlueprint(page, instrument);
    await waitForDraw(page, 'original', false);
    const element = await page.locator('#canvas').elementHandle();

    const begin = async () => {
      answer = runFrame('starting', 'old', 'starting');
      await waitForDraw(page, 'original', true);
      await page.waitForFunction(() => (window as any).caliperBlueprint.debugState().page.loadState === 'starting',
        null, { timeout: 0 });
      const observed = page.waitForResponse((reply) => reply.url().endsWith('/page.snapshot') && reply.ok() &&
        reply.json().then((env) => env.result?.frame_version === 'stale').catch(() => false), { timeout: 0 });
      answer = runFrame('stale', 'old', 'failed');
      await observed;
      // The next request follows application of the stale reply.
      await page.waitForRequest((request) => request.url().endsWith('/page.snapshot'), { timeout: 0 });
      expect((await pageState(page)).page.frameVersion).toBe('original');
      expect((await pageState(page)).page.covered).toBe(true);
      expect(await page.locator('#drawing').evaluate((drawing: HTMLElement) => drawing.inert)).toBe(true);
    };

    await begin();
    answer = runFrame('failed', 'old', 'restart_failed');
    await waitForDraw(page, 'failed', false);

    answer = runFrame('independent', 'attached', 'finished');
    await waitForDraw(page, 'independent', false);
    expect((await pageState(page)).page.run).toBe('attached');
    expect((await pageState(page)).page.loadState).toBe('finished');

    answer = runFrame('original', 'old', 'finished');
    await waitForDraw(page, 'original', false);
    await begin();
    answer = runFrame('replacement', 'new', 'finished');
    await waitForDraw(page, 'replacement', false);
    expect((await pageState(page)).page.run).toBe('new');
    expect(await element?.evaluate((canvas) => canvas === document.querySelector('#canvas'))).toBe(true);
  });

  test('a pinned viewer stays dim without input until a valid draw, then ends on refusal', async ({ page }, info) => {
    let failure: number | 'abort' | undefined;
    let answer = frame(instrument, 'first', 'a');
    const mock: MockApp = {
      snapshots: { [instrument]: () => answer }, requests: [], beforeSnapshot: () => failure,
    };
    await mockApp(page, mock);
    await openBlueprint(page, instrument);
    await waitForDraw(page, 'first', false);
    const canvas = page.locator('#canvas');
    const lock = (await pageState(page)).page.layoutLockButton;
    // Begin a real captured gesture. The loss must cancel it before the release.
    const box = (await canvas.boundingBox())!;
    await page.mouse.move(box.x + lock.x + lock.w / 2, box.y + lock.y + lock.h / 2);
    await page.mouse.down();
    failure = 'abort';
    await page.getByText('Disconnected from Caliper server', { exact: true }).waitFor({ timeout: 0 });
    await page.mouse.up();
    expect(await page.locator('#drawing').evaluate((element: HTMLElement) => element.inert)).toBe(true);
    expect((await pageState(page)).layoutLocked).toBe(false);
    await page.screenshot({ path: shotPath(info, 'disconnected-viewer'), timeout: 0 });

    const expired = page.waitForResponse((response) => response.url().endsWith('/page.snapshot') && response.status() === 408,
      { timeout: 0 });
    failure = 408;
    await expired;
    await page.waitForRequest((request) => request.url().endsWith('/page.snapshot'), { timeout: 0 });
    expect((await pageState(page)).disconnected).toBe(true);
    answer = { ok: false, error: { code: 'command.shutdown' } };
    failure = undefined;
    await page.waitForFunction(() => (window as any).caliperBlueprint.debugState().answer === 'command.shutdown', null, { timeout: 0 });
    expect((await pageState(page)).disconnected).toBe(true);

    await page.evaluate(() => {
      const acquire = GPUCanvasContext.prototype.getCurrentTexture;
      const fixture = { hold: true, skipped: false };
      Object.assign(window, { fixtureSurface: fixture });
      GPUCanvasContext.prototype.getCurrentTexture = function () {
        if (fixture.hold) {
          fixture.skipped = true;
          // Emdawn converts acquisition exceptions to a failed surface status.
          throw new DOMException('Surface is temporarily unavailable', 'InvalidStateError');
        }
        return acquire.call(this);
      };
    });
    answer = frame(instrument, 'recovered', 'a');
    await page.waitForFunction(() => {
      const app = window as any;
      return app.fixtureSurface.skipped && app.caliperBlueprint.debugState().page.frameVersion === 'recovered';
    }, null, { timeout: 0 });
    // The recovery body was applied, but its draw has not reached the queue.
    expect((await pageState(page)).disconnected).toBe(true);
    expect(await page.locator('#drawing').evaluate((drawing: HTMLElement) => drawing.inert)).toBe(true);
    await page.evaluate(() => { (window as any).fixtureSurface.hold = false; });
    await waitForDraw(page, 'recovered', false);
    expect((await pageState(page)).disconnected).toBe(false);
    expect((await pageState(page)).layoutLocked).toBe(false);
    await page.screenshot({ path: shotPath(info, 'reconnected-viewer'), timeout: 0 });

    failure = 401;
    await page.getByRole('heading', { name: 'Access refused' }).waitFor({ timeout: 0 });
    expect(await canvas.count()).toBe(0);
    expect(mock.requests.filter((r) => !r.name.startsWith('GET ')).every((r) =>
      r.name === 'page.snapshot' && r.args.instrument === instrument)).toBe(true);
  });
});
