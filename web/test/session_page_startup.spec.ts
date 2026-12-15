// The start of Caliper Web's instrument page on a display of device scale 2, as a Retina display shows it: the
// module page opens, takes one answer of page.snapshot right after its first frame, and must keep drawing.
//
// The answer, tests/draw_parity/session/grand_tour.json, is the Grand Tour of the MNIST example as the app gave it
// to the page, captured with page.snapshot from the app on examples/mnist/mnist.py --seed 1, paused at step 5352.
// Its two UI pieces draw text and images. While the page draws its first text at scale 2 the font atlas grows,
// and Dear ImGui destroys the texture that it replaced. A UI piece that then replayed a frame kept from before
// the growth sent that destroyed texture to WebGPU, and the page's frame loop stopped with a page error
// (createBindGroup: "Required member is undefined"). That stopped 7 of 76 starts on the Mac's GPU.
//
// The test starts the page 40 times, each in a fresh browser context. A fault that stops 1 start in 8 passes 40
// starts with a chance of (7/8)^40, under 1 in 200, and one that stops 1 in 11, as measured, with (10/11)^40,
// about 1 in 45. Each start must reach 30 frames after the answer with no page error and the two panels drawn.

import { test, expect } from '@playwright/test';
import fs from 'node:fs';
import path from 'node:path';
import { REPO } from './util.js';
import { applySnapshot, MODULE_FILES, openSessionPage, pageStats, WASM } from './session-page.js';

const ANSWER = path.join(REPO, 'tests', 'draw_parity', 'session', 'grand_tour.json');
const STARTS = 40;

test.beforeEach(({}, info) => {
  test.skip(info.project.name === 'canvas2d', 'the page draws with WebGPU, which the canvas2d project disables');
  test.skip(!MODULE_FILES.every((f) => fs.existsSync(path.join(WASM, f))), `needs the WebAssembly views in ${WASM}`);
});

test('the instrument page keeps drawing after it starts at device scale 2', async ({ browser }) => {
  test.setTimeout(STARTS * 60_000);
  const answer = fs.readFileSync(ANSWER, 'utf8');
  const stopped: string[] = [];
  for (let n = 1; n <= STARTS; n++) {
    const context = await browser.newContext({ viewport: { width: 1280, height: 800 }, deviceScaleFactor: 2 });
    const page = await context.newPage();
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    try {
      await openSessionPage(page, 'grand_tour', 1280, 800);
      await applySnapshot(page, answer);
      const applied = await page.evaluate(() => ((globalThis as any).M.caliperStats ?? {}).frames ?? 0);
      await page.waitForFunction((at) => (((globalThis as any).M.caliperStats ?? {}).frames ?? 0) >= at + 30, applied,
        { timeout: 60_000 }).catch(() => errors.push(`fewer than 30 frames after the answer`));
      if (!errors.length) {
        const st = await pageStats(page);
        const drawn = Object.values(st.panels ?? {}).filter((p: any) => p.prepared).length;
        if (st.instrument !== 'grand_tour' || drawn !== 2) errors.push(`instrument ${st.instrument}, ${drawn} panels drawn`);
      }
    } finally {
      await context.close();
    }
    if (errors.length) stopped.push(`start ${n}: ${errors.join('; ')}`);
  }
  console.log(`[${test.info().project.name}] session page starts: ${STARTS - stopped.length} of ${STARTS} kept drawing`);
  expect(stopped, 'every start keeps drawing').toEqual([]);
});
