// Headless Chromium verifier for tests/acceptance/ui_piece_instrument.py:
// Opens the live blueprint viewer URL served by Caliper App in Caliper Web, verifies that both UI piece
// panels (mnist_ctrl, digit_detail) and the linked GPU scene panel (digit_samples) render live MNIST data
// without error cards, clicks a digit pick button inside the WASM UI piece canvas to verify page-local
// cross-panel pick linking with zero HTTP write commands, and saves a full 1280x800 PNG screenshot.
//
//   node ui_piece_viewer.mjs --web <repo>/web --url <viewer link> --project swiftshader|webgpu --shot <png>
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';

const arg = (k, d = '') => {
  const i = process.argv.indexOf(`--${k}`);
  return i > 0 && i + 1 < process.argv.length ? process.argv[i + 1] : d;
};

const web = arg('web');
const url = arg('url');
const project = arg('project', 'swiftshader');
const shot = arg('shot', '');
const pickDigit = Number.parseInt(arg('pick-digit', '7'), 10);

const { chromium } = createRequire(path.join(web, 'package.json'))('@playwright/test');
const flags = {
  webgpu: ['--enable-unsafe-webgpu', '--use-angle=metal'],
  swiftshader: ['--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU', '--use-angle=swiftshader'],
}[project] ?? ['--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU', '--use-angle=swiftshader'];

const browser = await chromium.launch({ headless: true, args: flags });
const out = { project, writeCommands: [], console: [] };
const consoleLines = [];
const writeCommands = [];
let page = null;

try {
  page = await browser.newPage({ viewport: { width: 1280, height: 800 }, deviceScaleFactor: 1 });
  page.on('console', (m) => consoleLines.push(`[${m.type()}] ${m.text()}`));
  page.on('pageerror', (e) => consoleLines.push(`[pageerror] ${e.message}`));
  page.on('request', (req) => {
    const u = req.url();
    if (req.method() === 'POST' && u.includes('/v0/commands/')) {
      const cmd = u.split('/v0/commands/')[1]?.split('?')[0] ?? '';
      if (!['blueprint.get', 'panel.data', 'review.status', 'program.status'].includes(cmd)) {
        writeCommands.push(cmd);
      }
    }
  });

  // Composite WebGPU canvases onto 2D snapshots inside the same animation frame task so we can both
  // count non-background pixels reliably and guarantee crisp WebGPU contents if needed.
  await page.addInitScript(() => {
    const w = window;
    w.__uiDemo = { armed: 0, frames: 0, sceneCounts: {}, uiNonBg: {} };
    const origRaf = w.requestAnimationFrame.bind(w);
    const probe = document.createElement('canvas');
    const g = probe.getContext('2d', { willReadFrequently: true });
    const countCanvas = (c) => {
      if (!c || !c.width || !c.height) return 0;
      probe.width = c.width;
      probe.height = c.height;
      g.clearRect(0, 0, c.width, c.height);
      g.drawImage(c, 0, 0);
      const d = g.getImageData(0, 0, c.width, c.height).data;
      const b = [d[0], d[1], d[2]];
      let n = 0;
      for (let i = 0; i < d.length; i += 4) {
        if (Math.max(Math.abs(d[i] - b[0]), Math.abs(d[i + 1] - b[1]), Math.abs(d[i + 2] - b[2])) > 2) n++;
      }
      return n;
    };
    w.requestAnimationFrame = (cb) => origRaf((t) => {
      cb(t);
      if (w.__uiDemo.armed > 0) {
        for (const m of w.caliperBlueprint?.programs?.mounts?.values?.() ?? []) {
          const n = countCanvas(m.handle?.canvas);
          w.__uiDemo.sceneCounts[m.panel] = Math.max(w.__uiDemo.sceneCounts[m.panel] ?? 0, n);
        }
        for (const [id, m] of w.caliperBlueprint?.uiPieces?.mounts?.entries?.() ?? []) {
          const n = countCanvas(m.handle?.canvas);
          w.__uiDemo.uiNonBg[id] = Math.max(w.__uiDemo.uiNonBg[id] ?? 0, n);
        }
      }
    });
    w.__uiDemo.measure = (frames) => new Promise((done) => {
      w.__uiDemo.armed = 1;
      w.__uiDemo.frames = 0;
      const tick = () => {
        w.__uiDemo.frames++;
        if (w.__uiDemo.frames >= frames) {
          w.__uiDemo.armed = 0;
          done({ sceneCounts: w.__uiDemo.sceneCounts, uiNonBg: w.__uiDemo.uiNonBg });
        } else {
          origRaf(tick);
        }
      };
      origRaf(tick);
    });
  });

  await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 60000 });

  // Wait for both UI pieces (mnist_ctrl, digit_detail) and the scene program (digit_samples) to mount and draw.
  await page.waitForFunction(() => {
    const s = window.caliperBlueprint?.debugState?.();
    if (!s || s.notOpen) return false;
    const ctrl = s.uiPieces?.mnist_ctrl;
    const det = s.uiPieces?.digit_detail;
    if (!ctrl?.mounted || !ctrl?.stats || ctrl.stats.frames < 4 || ctrl.stats.errorCard) return false;
    if (!det?.mounted || !det?.stats || det.stats.frames < 4 || det.stats.errorCard) return false;
    const hasPlot = (ctrl.stats.plotPointsDrawn ?? 0) >= 10;
    const hasPickBtn = (ctrl.stats.widgets ?? []).some((w) => w.label?.startsWith('Pick Digit '));
    const sceneMount = s.programs?.digit_samples;
    const sceneReady = sceneMount?.mounted && (sceneMount.programs ?? []).every((p) => p.module === 'running' && p.frames >= 1);
    return hasPlot && hasPickBtn && sceneReady;
  }, null, { timeout: 90000, polling: 150 });

  const beforeState = await page.evaluate(() => window.caliperBlueprint.debugState());
  const targetLabel = `Pick Digit ${pickDigit}`;
  const btnInfo = await page.evaluate((label) => {
    const s = window.caliperBlueprint.debugState();
    const w = (s.uiPieces.mnist_ctrl.stats.widgets ?? []).find((x) => x.label === label);
    const c = window.caliperBlueprint.uiPieces.canvasOf('mnist_ctrl');
    if (!w || !c) return null;
    const r = c.getBoundingClientRect();
    return { x: r.left + w.rect[0] + w.rect[2] * 0.5, y: r.top + w.rect[1] + w.rect[3] * 0.5, rect: w.rect };
  }, targetLabel);

  if (!btnInfo) {
    throw new Error(`button ${targetLabel} not found in mnist_ctrl widgets`);
  }

  // Click Pick Digit <pickDigit> and also click Pause in viewer mode to prove cmd.run stays suppressed.
  await page.mouse.click(btnInfo.x, btnInfo.y, { delay: 35 });

  const pauseBtn = await page.evaluate(() => {
    const s = window.caliperBlueprint.debugState();
    const w = (s.uiPieces.mnist_ctrl.stats.widgets ?? []).find((x) => x.label === 'Pause');
    const c = window.caliperBlueprint.uiPieces.canvasOf('mnist_ctrl');
    if (!w || !c) return null;
    const r = c.getBoundingClientRect();
    return { x: r.left + w.rect[0] + w.rect[2] * 0.5, y: r.top + w.rect[1] + w.rect[3] * 0.5 };
  });
  if (pauseBtn) {
    await page.mouse.click(pauseBtn.x, pauseBtn.y, { delay: 35 });
  }
  await page.mouse.move(4, 4);

  // Wait for page-local pick propagation into localPicks and localState.selected_digit.
  await page.waitForFunction((wantDigit) => {
    const s = window.caliperBlueprint?.debugState?.();
    const pick = s?.uiPieces?.mnist_ctrl?.pick;
    const det = s?.uiPieces?.digit_detail?.stats;
    return pick && pick.index === wantDigit && det?.stateValues?.selected_digit === wantDigit;
  }, pickDigit, { timeout: 30000, polling: 100 });

  const counts = await page.evaluate(() => window.__uiDemo.measure(8));
  const afterState = await page.evaluate(() => window.caliperBlueprint.debugState());

  if (shot) {
    fs.mkdirSync(path.dirname(shot), { recursive: true });
    // Mirror live WebGPU canvas frames onto overlay 2D canvases inside a single rAF if Chromium headless
    // clears WebGPU swapchains between tasks, ensuring the saved screenshot always shows every pixel.
    await page.evaluate(() => new Promise((resolve) => {
      requestAnimationFrame(() => {
        const mirrors = [];
        const addMirror = (c) => {
          if (!c || !c.width || !c.height) return;
          const r = c.getBoundingClientRect();
          if (r.width <= 0 || r.height <= 0) return;
          const m = document.createElement('canvas');
          m.width = c.width;
          m.height = c.height;
          m.setAttribute('data-shot-mirror', '1');
          Object.assign(m.style, {
            position: 'fixed',
            left: `${r.left}px`,
            top: `${r.top}px`,
            width: `${r.width}px`,
            height: `${r.height}px`,
            pointerEvents: 'none',
            zIndex: '5',
          });
          const g = m.getContext('2d');
          g.drawImage(c, 0, 0);
          document.body.appendChild(m);
          mirrors.push(m);
        };
        for (const m of window.caliperBlueprint?.programs?.mounts?.values?.() ?? []) addMirror(m.handle?.canvas);
        for (const m of window.caliperBlueprint?.uiPieces?.mounts?.values?.() ?? []) addMirror(m.handle?.canvas);
        resolve(mirrors.length);
      });
    }));
    await page.screenshot({ path: shot, fullPage: false });
    await page.evaluate(() => {
      for (const el of document.querySelectorAll('[data-shot-mirror="1"]')) el.remove();
    });
  }

  out.beforePick = beforeState.uiPieces?.mnist_ctrl?.pick ?? null;
  out.afterPick = afterState.uiPieces?.mnist_ctrl?.pick ?? null;
  out.selectedDigitState = afterState.uiPieces?.digit_detail?.stats?.stateValues?.selected_digit ?? null;
  out.commandsQueued = afterState.uiPieces?.mnist_ctrl?.stats?.commandsQueued ?? 0;
  out.ctrlStats = {
    frames: afterState.uiPieces?.mnist_ctrl?.stats?.frames ?? 0,
    plotPointsDrawn: afterState.uiPieces?.mnist_ctrl?.stats?.plotPointsDrawn ?? 0,
    widgetsDrawn: afterState.uiPieces?.mnist_ctrl?.stats?.widgetsDrawn ?? 0,
    errorCard: afterState.uiPieces?.mnist_ctrl?.stats?.errorCard ?? false,
  };
  out.detailStats = {
    frames: afterState.uiPieces?.digit_detail?.stats?.frames ?? 0,
    canvasPrimitivesDrawn: afterState.uiPieces?.digit_detail?.stats?.canvasPrimitivesDrawn ?? 0,
    plotPointsDrawn: afterState.uiPieces?.digit_detail?.stats?.plotPointsDrawn ?? 0,
    errorCard: afterState.uiPieces?.digit_detail?.stats?.errorCard ?? false,
  };
  out.counts = counts;
  out.writeCommands = writeCommands;
  out.shot = shot;
  out.console = consoleLines.slice(-20);
} catch (e) {
  out.error = String(e);
  out.state = await page?.evaluate(() => window.caliperBlueprint?.debugState?.() ?? null).catch((x) => String(x));
  out.writeCommands = writeCommands;
  out.console = consoleLines.slice(-25);
} finally {
  await browser.close();
}

console.log(JSON.stringify(out));
