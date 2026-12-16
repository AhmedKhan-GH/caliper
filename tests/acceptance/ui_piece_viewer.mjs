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
import { installPanelPixelProbe, redactCredentials } from '../programmable_graphics/viewer_page.mjs';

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
  page.on('console', (m) => consoleLines.push(`[${m.type()}] ${redactCredentials(m.text())}`));
  page.on('pageerror', (e) => consoleLines.push(`[pageerror] ${redactCredentials(e.message)}`));
  page.on('request', (req) => {
    const u = req.url();
    if (req.method() === 'POST' && u.includes('/v0/commands/')) {
      const cmd = u.split('/v0/commands/')[1]?.split('?')[0] ?? '';
      if (!['blueprint.get', 'panel.data', 'review.status', 'program.status', 'page.snapshot'].includes(cmd)) {
        writeCommands.push(cmd);
      }
    }
  });

  await page.addInitScript(installPanelPixelProbe, { rectKey: 'contentRect', tolerance: 2 });

  await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 60000 });

  // The pieces can publish on different draws. Check each published output.
  await Promise.all([
    page.waitForFunction(() => {
      const s = window.caliperBlueprint?.debugState?.();
      const ctrl = s?.page.uiPieces?.mnist_ctrl;
      if (s?.notOpen || !ctrl?.published || ctrl.frames < 4 || ctrl.errorCard ||
          !s.page.panels?.mnist_ctrl?.contentRect) return false;
      const widgets = ctrl.widgets;
      return widgets.some((w) => w.kind === 'plot' && w.label === 'Probe Confusion Matrix (512)') &&
        widgets.some((w) => w.kind === 'plot' && w.label === 'Per-Class Probe Accuracy (%)') &&
        !widgets.some((w) => w.label?.startsWith('Pick Digit '));
    }, null, { timeout: 90000, polling: 'raf' }),
    page.waitForFunction(() => {
      const s = window.caliperBlueprint?.debugState?.();
      const dig = s?.page.uiPieces?.digit_samples;
      return !s?.notOpen && dig?.published && dig.frames >= 4 && !dig.errorCard &&
        s.page.panels?.digit_samples?.contentRect &&
        dig.widgets.some((w) => w.kind === 'image' && w.label?.startsWith('probe_tile_'));
    }, null, { timeout: 90000, polling: 'raf' }),
  ]);

  const widgetPt = async (panelId, label, fx, fy) => {
    const result = await page.waitForFunction(({ pid, lbl, rx, ry }) => {
      const piece = window.caliperBlueprint.debugState().page.uiPieces?.[pid];
      const canvas = document.querySelector('#canvas');
      if (!piece?.published || !canvas) return false;
      const w = piece.widgets.find((widget) => widget.label === lbl);
      if (!w) return { point: null };
      const r = canvas.getBoundingClientRect();
      return {
        point: {
          x: r.left + w.rect[0] + w.rect[2] * rx,
          y: r.top + w.rect[1] + w.rect[3] * ry,
          rect: w.rect,
        },
      };
    }, { pid: panelId, lbl: label, rx: fx, ry: fy }, { timeout: 30000, polling: 'raf' });
    return (await result.jsonValue()).point;
  };

  const waitForGallery = async (entity, matrix) => {
    const selection = await page.waitForFunction(({ entity, matrix }) => {
      const facts = window.caliperBlueprint?.debugState?.().page;
      const pick = facts?.picks?.mnist_ctrl;
      const state = facts?.states;
      const gallery = facts?.uiPieces?.digit_samples;
      if (pick?.entity !== entity || typeof pick.row !== 'number' || !gallery) return false;
      if (matrix ? typeof pick.column !== 'number' || pick.column < 0 : pick.row < 5) return false;
      if (state?.selected_true !== pick.row || state?.selected_pred !== (matrix ? pick.column : -1)) return false;
      return { pick, frame: gallery.frames };
    }, { entity, matrix }, { timeout: 30000, polling: 100 });
    const { pick, frame } = await selection.jsonValue();
    // The state is common to the page. Wait for the gallery to draw with the selection.
    await page.waitForFunction(({ frame, row, column, matrix }) => {
      const facts = window.caliperBlueprint?.debugState?.().page;
      const gallery = facts?.uiPieces?.digit_samples;
      if (!gallery?.published || gallery.frames <= frame || gallery.errorCard) return false;
      if (facts.states?.selected_true !== row || facts.states?.selected_pred !== column) return false;
      return !matrix || gallery.widgets.some((w) => w.kind === 'image' && w.label?.startsWith('probe_tile_'));
    }, { frame, row: pick.row, column: matrix ? pick.column : -1, matrix }, { timeout: 30000, polling: 'raf' });
    return pick;
  };

  // 1. Click a bar in "Per-Class Probe Accuracy (%)" (digit 7 sits near fx=0.79, fy=0.52).
  const barPt = await widgetPt('mnist_ctrl', 'Per-Class Probe Accuracy (%)', 0.79, 0.52);
  if (!barPt) throw new Error('Per-Class Probe Accuracy (%) plot not found in mnist_ctrl widgets');
  await page.mouse.move(barPt.x, barPt.y);
  await page.waitForTimeout(80);
  await page.mouse.click(barPt.x, barPt.y, { delay: 35 });

  const barPick = await waitForGallery('class_accuracy', false);

  // 2. Click a diagonal cell in "Probe Confusion Matrix (512)" (around cell (4, 4) near fx=0.55, fy=0.47).
  const cmPt = await widgetPt('mnist_ctrl', 'Probe Confusion Matrix (512)', 0.55, 0.47);
  if (!cmPt) throw new Error('Probe Confusion Matrix (512) plot not found in mnist_ctrl widgets');
  await page.mouse.move(cmPt.x, cmPt.y);
  await page.waitForTimeout(80);
  await page.mouse.click(cmPt.x, cmPt.y, { delay: 35 });

  await waitForGallery('confusion_matrix', true);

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

  const uiNonBg = await page.evaluate(() => window.__panelPixels.measure(8, ['mnist_ctrl', 'digit_samples']));
  const { ctrl, dig, pick, states } = await page.evaluate(async (capture) => {
    let ctrl, gallery;
    const end = performance.now() + 30000;
    while (performance.now() < end) {
      const error = await window.__panelPixels.afterDraw((canvas) => {
        const facts = window.caliperBlueprint.debugState().page;
        const currentCtrl = facts.uiPieces?.mnist_ctrl;
        const dig = facts.uiPieces?.digit_samples;
        if (currentCtrl?.errorCard || dig?.errorCard) return 'A UI piece showed an error card';
        if (currentCtrl?.published) ctrl = currentCtrl;
        if (!dig?.published || gallery) return;
        gallery = { dig, pick: facts.picks?.mnist_ctrl ?? null, states: facts.states ?? null };
        if (!capture) return;

        // Copy the same rendered frame that supplied the gallery diagnostics.
        const r = canvas.getBoundingClientRect();
        const mirror = document.createElement('canvas');
        mirror.width = canvas.width;
        mirror.height = canvas.height;
        mirror.id = 'shot-mirror';
        Object.assign(mirror.style, {
          position: 'fixed',
          left: `${r.left}px`,
          top: `${r.top}px`,
          width: `${r.width}px`,
          height: `${r.height}px`,
          pointerEvents: 'none',
          zIndex: '5',
        });
        mirror.getContext('2d').drawImage(canvas, 0, 0);
        document.body.appendChild(mirror);
      });
      if (error) throw new Error(error);
      if (ctrl && gallery) return { ctrl, ...gallery };
    }
    throw new Error('The control and gallery did not both publish after the interaction');
  }, Boolean(shot));

  if (shot) {
    fs.mkdirSync(path.dirname(shot), { recursive: true });
    await page.screenshot({ path: shot, fullPage: false });
    await page.evaluate(() => {
      document.querySelector('#shot-mirror')?.remove();
    });
  }

  out.afterBarPick = barPick;
  out.afterCellPick = pick;
  out.digitSamplesStates = states;
  out.digitTileCount = (dig?.widgets ?? []).filter((w) => w.kind === 'image' && w.label?.startsWith('probe_tile_')).length;
  out.commandsQueued = ctrl?.commandsQueued ?? 0;
  out.ctrlStats = {
    frames: ctrl?.frames ?? 0,
    plotPointsDrawn: ctrl?.plotPointsDrawn ?? 0,
    widgetsDrawn: ctrl?.widgetsDrawn ?? 0,
    errorCard: ctrl?.errorCard ?? false,
  };
  out.digitStats = {
    frames: dig?.frames ?? 0,
    widgetsDrawn: dig?.widgetsDrawn ?? 0,
    errorCard: dig?.errorCard ?? false,
  };
  out.counts = { uiNonBg };
  out.writeCommands = writeCommands;
  out.shot = shot;
  out.console = consoleLines.slice(-20);
} catch (e) {
  out.error = redactCredentials(String(e));
  out.state = await page?.evaluate(() => window.caliperBlueprint?.debugState() ?? null)
    .catch((x) => redactCredentials(String(x)));
  out.writeCommands = writeCommands;
  out.console = consoleLines.slice(-25);
} finally {
  await browser.close();
}

console.log(JSON.stringify(out));
