// Headless Chromium verifier for tests/acceptance/ui_piece_instrument.py:
// Opens the live blueprint viewer URL served by Caliper App in Caliper Web, verifies that both UI piece
// panels (mnist_ctrl and digit_samples) render live MNIST data without error cards, exercises direct
// plot clicks on the Per-Class Probe Accuracy bar chart and the 10x10 Probe Confusion Matrix heatmap
// (plus live matrix hover readout) to verify page-local cross-panel linking into the 28x28 ui.image
// digit gallery with zero HTTP write commands, and saves a full 1280x800 PNG screenshot.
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

  await page.addInitScript(() => {
    const w = window;
    w.__uiDemo = { armed: 0, frames: 0, uiNonBg: {} };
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
          done({ uiNonBg: w.__uiDemo.uiNonBg });
        } else {
          origRaf(tick);
        }
      };
      origRaf(tick);
    });
  });

  await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 60000 });

  // Wait for both UI pieces (mnist_ctrl and digit_samples) to mount, receive live tensors, and draw.
  await page.waitForFunction(() => {
    const s = window.caliperBlueprint?.debugState?.();
    if (!s || s.notOpen) return false;
    const ctrl = s.uiPieces?.mnist_ctrl;
    const dig = s.uiPieces?.digit_samples;
    if (!ctrl?.mounted || !ctrl?.stats || ctrl.stats.frames < 4 || ctrl.stats.errorCard) return false;
    if (!dig?.mounted || !dig?.stats || dig.stats.frames < 4 || dig.stats.errorCard) return false;
    const widgets = ctrl.stats.widgets ?? [];
    const hasCm = widgets.some((w) => w.kind === 'plot' && w.label === 'Probe Confusion Matrix (512)');
    const hasBars = widgets.some((w) => w.kind === 'plot' && w.label === 'Per-Class Probe Accuracy (%)');
    const noLegacyPickBtn = !widgets.some((w) => w.label?.startsWith('Pick Digit '));
    const hasDigitTiles = (dig.stats.widgets ?? []).some((w) => w.kind === 'image' && w.label?.startsWith('probe_tile_'));
    return hasCm && hasBars && noLegacyPickBtn && hasDigitTiles;
  }, null, { timeout: 90000, polling: 150 });

  const widgetPt = async (panelId, label, fx, fy) => page.evaluate(({ pid, lbl, rx, ry }) => {
    const s = window.caliperBlueprint.debugState();
    const w = (s.uiPieces?.[pid]?.stats?.widgets ?? []).find((x) => x.label === lbl);
    const c = window.caliperBlueprint.uiPieces.canvasOf(pid);
    if (!w || !c) return null;
    const r = c.getBoundingClientRect();
    return {
      x: r.left + w.rect[0] + w.rect[2] * rx,
      y: r.top + w.rect[1] + w.rect[3] * ry,
      rect: w.rect,
    };
  }, { pid: panelId, lbl: label, rx: fx, ry: fy });

  // 1. Click a bar in "Per-Class Probe Accuracy (%)" (digit 7 sits near fx=0.79, fy=0.52).
  const barPt = await widgetPt('mnist_ctrl', 'Per-Class Probe Accuracy (%)', 0.79, 0.52);
  if (!barPt) throw new Error('Per-Class Probe Accuracy (%) plot not found in mnist_ctrl widgets');
  await page.mouse.move(barPt.x, barPt.y);
  await page.waitForTimeout(80);
  await page.mouse.click(barPt.x, barPt.y, { delay: 35 });

  await page.waitForFunction(() => {
    const s = window.caliperBlueprint?.debugState?.();
    const pick = s?.uiPieces?.mnist_ctrl?.pick;
    const sv = s?.uiPieces?.digit_samples?.stats?.stateValues;
    return (
      pick?.entity === 'class_accuracy' &&
      typeof pick.row === 'number' &&
      pick.row >= 5 &&
      sv?.selected_true === pick.row &&
      sv?.selected_pred === -1
    );
  }, null, { timeout: 30000, polling: 100 });

  const afterBarState = await page.evaluate(() => window.caliperBlueprint.debugState());
  const barPick = afterBarState.uiPieces?.mnist_ctrl?.pick ?? null;

  // 2. Click a diagonal cell in "Probe Confusion Matrix (512)" (around cell (4, 4) near fx=0.55, fy=0.47).
  const cmPt = await widgetPt('mnist_ctrl', 'Probe Confusion Matrix (512)', 0.55, 0.47);
  if (!cmPt) throw new Error('Probe Confusion Matrix (512) plot not found in mnist_ctrl widgets');
  await page.mouse.move(cmPt.x, cmPt.y);
  await page.waitForTimeout(80);
  await page.mouse.click(cmPt.x, cmPt.y, { delay: 35 });

  await page.waitForFunction(() => {
    const s = window.caliperBlueprint?.debugState?.();
    const pick = s?.uiPieces?.mnist_ctrl?.pick;
    const dig = s?.uiPieces?.digit_samples?.stats;
    const sv = dig?.stateValues;
    const tiles = (dig?.widgets ?? []).filter((w) => w.kind === 'image' && w.label?.startsWith('probe_tile_'));
    return (
      pick?.entity === 'confusion_matrix' &&
      typeof pick.row === 'number' &&
      typeof pick.column === 'number' &&
      pick.column >= 0 &&
      sv?.selected_true === pick.row &&
      sv?.selected_pred === pick.column &&
      tiles.length >= 1
    );
  }, null, { timeout: 30000, polling: 100 });

  // Also click Pause in viewer mode to prove cmd.run stays suppressed, then return pointer to hover a matrix cell!
  const pausePt = await widgetPt('mnist_ctrl', 'Pause', 0.5, 0.5);
  if (pausePt) {
    await page.mouse.click(pausePt.x, pausePt.y, { delay: 35 });
  }
  const hoverPt = await widgetPt('mnist_ctrl', 'Probe Confusion Matrix (512)', 0.64, 0.56);
  if (hoverPt) {
    await page.mouse.move(hoverPt.x, hoverPt.y);
    await page.waitForTimeout(120);
  }

  const counts = await page.evaluate(() => window.__uiDemo.measure(8));
  const afterState = await page.evaluate(() => window.caliperBlueprint.debugState());

  if (shot) {
    fs.mkdirSync(path.dirname(shot), { recursive: true });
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

  const digWidgets = afterState.uiPieces?.digit_samples?.stats?.widgets ?? [];
  out.afterBarPick = barPick;
  out.afterCellPick = afterState.uiPieces?.mnist_ctrl?.pick ?? null;
  out.digitSamplesStates = afterState.uiPieces?.digit_samples?.stats?.stateValues ?? null;
  out.digitTileCount = digWidgets.filter((w) => w.kind === 'image' && w.label?.startsWith('probe_tile_')).length;
  out.commandsQueued = afterState.uiPieces?.mnist_ctrl?.stats?.commandsQueued ?? 0;
  out.ctrlStats = {
    frames: afterState.uiPieces?.mnist_ctrl?.stats?.frames ?? 0,
    plotPointsDrawn: afterState.uiPieces?.mnist_ctrl?.stats?.plotPointsDrawn ?? 0,
    widgetsDrawn: afterState.uiPieces?.mnist_ctrl?.stats?.widgetsDrawn ?? 0,
    errorCard: afterState.uiPieces?.mnist_ctrl?.stats?.errorCard ?? false,
  };
  out.digitStats = {
    frames: afterState.uiPieces?.digit_samples?.stats?.frames ?? 0,
    widgetsDrawn: afterState.uiPieces?.digit_samples?.stats?.widgetsDrawn ?? 0,
    errorCard: afterState.uiPieces?.digit_samples?.stats?.errorCard ?? false,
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
