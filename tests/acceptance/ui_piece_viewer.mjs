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
  await Promise.all(['mnist_ctrl', 'digit_samples'].map(async (panel) => {
    const ready = await page.waitForFunction((panel) => {
      if (window.caliperStats?.error) throw new Error(window.caliperStats.error);
      const s = window.caliperBlueprint?.debugState?.();
      if (s?.state && document.querySelector('#status')?.hidden) throw new Error(s.state);
      const piece = s?.page.uiPieces?.[panel];
      if (piece?.errorCard || piece?.stopped) throw new Error(`${panel}: ${piece.message || piece.state}`);
      if (s?.notOpen || !piece?.published || piece.frames < 4 || !s.page.panels?.[panel]?.contentRect) return false;
      const widgets = piece.widgets;
      if (panel === 'digit_samples') return widgets.some((w) => w.kind === 'image' && w.label?.startsWith('probe_tile_'));
      return widgets.some((w) => w.kind === 'plot' && w.label === 'Probe Confusion Matrix (512)') &&
        widgets.some((w) => w.kind === 'plot' && w.label === 'Per-Class Probe Accuracy (%)') &&
        !widgets.some((w) => w.label?.startsWith('Pick Digit '));
    }, panel, { timeout: 0 });
    await ready.dispose();
  }));

  const widgetPt = async (panelId, label, fx, fy) => {
    const result = await page.waitForFunction(({ pid, lbl, rx, ry }) => {
      if (window.caliperStats?.error) throw new Error(window.caliperStats.error);
      const piece = window.caliperBlueprint.debugState().page.uiPieces?.[pid];
      if (piece?.errorCard || piece?.stopped) throw new Error(`${pid}: ${piece.message || piece.state}`);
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
    }, { pid: panelId, lbl: label, rx: fx, ry: fy }, { timeout: 0 });
    const { point } = await result.jsonValue();
    await result.dispose();
    return point;
  };

  const waitForGallery = async (entity, matrix) => {
    const selection = await page.waitForFunction(({ entity, matrix }) => {
      if (window.caliperStats?.error) throw new Error(window.caliperStats.error);
      const facts = window.caliperBlueprint?.debugState?.().page;
      const pick = facts?.picks?.mnist_ctrl;
      const state = facts?.states;
      const gallery = facts?.uiPieces?.digit_samples;
      const control = facts?.uiPieces?.mnist_ctrl;
      if (control?.errorCard || control?.stopped || gallery?.errorCard || gallery?.stopped) {
        throw new Error('A UI piece stopped or showed an error card');
      }
      if (pick?.entity !== entity || typeof pick.row !== 'number' || !gallery) return false;
      if (matrix ? typeof pick.column !== 'number' || pick.column < 0 : pick.row < 5) return false;
      if (state?.selected_true !== pick.row || state?.selected_pred !== (matrix ? pick.column : -1)) return false;
      return { pick, frame: gallery.frames };
    }, { entity, matrix }, { timeout: 0 });
    const { pick, frame } = await selection.jsonValue();
    await selection.dispose();
    // The state is common to the page. Wait for the gallery to draw with the selection.
    const published = await page.waitForFunction(({ frame, row, column, matrix }) => {
      if (window.caliperStats?.error) throw new Error(window.caliperStats.error);
      const facts = window.caliperBlueprint?.debugState?.().page;
      const gallery = facts?.uiPieces?.digit_samples;
      if (gallery?.errorCard || gallery?.stopped) throw new Error(`digit_samples: ${gallery.message || gallery.state}`);
      if (!gallery?.published || gallery.frames <= frame) return false;
      if (facts.states?.selected_true !== row || facts.states?.selected_pred !== column) return false;
      return !matrix || gallery.widgets.some((w) => w.kind === 'image' && w.label?.startsWith('probe_tile_'));
    }, { frame, row: pick.row, column: matrix ? pick.column : -1, matrix }, { timeout: 0 });
    await published.dispose();
    return pick;
  };

  const waitForControlDraw = async () => {
    const before = await page.evaluate(() => window.caliperBlueprint.debugState().page.uiPieces?.mnist_ctrl?.frames ?? 0);
    const drawn = await page.waitForFunction((before) => {
      if (window.caliperStats?.error) throw new Error(window.caliperStats.error);
      const control = window.caliperBlueprint.debugState().page.uiPieces?.mnist_ctrl;
      if (control?.errorCard || control?.stopped) throw new Error(`mnist_ctrl: ${control.message || control.state}`);
      if (!control?.published || control.frames <= before) return false;
      return { frame: control.frames, commandsQueued: control.commandsQueued };
    }, before, { timeout: 0 });
    const draw = await drawn.jsonValue();
    await drawn.dispose();
    return draw;
  };

  const clickWidget = async ({ x, y }) => {
    await page.mouse.move(x, y);
    await waitForControlDraw();
    await page.mouse.down();
    await waitForControlDraw();
    await page.mouse.up();
  };

  // 1. Click a bar in "Per-Class Probe Accuracy (%)" (digit 7 sits near fx=0.79, fy=0.52).
  const barPt = await widgetPt('mnist_ctrl', 'Per-Class Probe Accuracy (%)', 0.79, 0.52);
  if (!barPt) throw new Error('Per-Class Probe Accuracy (%) plot not found in mnist_ctrl widgets');
  await clickWidget(barPt);

  const barPick = await waitForGallery('class_accuracy', false);

  // 2. Click a diagonal cell in "Probe Confusion Matrix (512)" (around cell (4, 4) near fx=0.55, fy=0.47).
  const cmPt = await widgetPt('mnist_ctrl', 'Probe Confusion Matrix (512)', 0.55, 0.47);
  if (!cmPt) throw new Error('Probe Confusion Matrix (512) plot not found in mnist_ctrl widgets');
  await clickWidget(cmPt);

  await waitForGallery('confusion_matrix', true);

  // Click Pause in viewer mode, then check the gallery after the control publishes again.
  const pausePt = await widgetPt('mnist_ctrl', 'Pause', 0.5, 0.5);
  if (!pausePt) throw new Error('Pause button not found in mnist_ctrl widgets');
  await clickWidget(pausePt);
  out.viewerPause = await waitForControlDraw();
  const hoverPt = await widgetPt('mnist_ctrl', 'Probe Confusion Matrix (512)', 0.64, 0.56);
  if (hoverPt) {
    await page.mouse.move(hoverPt.x, hoverPt.y);
    await waitForControlDraw();
  }

  const uiNonBg = await page.evaluate(() => window.__panelPixels.measure(8, ['mnist_ctrl', 'digit_samples']));
  const { ctrl, dig, pick, states } = await page.evaluate(async (capture) => {
    let ctrl, gallery;
    const before = window.caliperBlueprint.debugState().page.uiPieces ?? {};
    while (!ctrl || !gallery) {
      if (window.caliperStats?.error) throw new Error(window.caliperStats.error);
      const error = await window.__panelPixels.afterDraw((canvas, panels) => {
        const facts = window.caliperBlueprint.debugState().page;
        const currentCtrl = facts.uiPieces?.mnist_ctrl;
        const dig = facts.uiPieces?.digit_samples;
        if (currentCtrl?.errorCard || currentCtrl?.stopped || dig?.errorCard || dig?.stopped) {
          return 'A UI piece stopped or showed an error card';
        }
        if (panels?.mnist_ctrl?.contentRect && currentCtrl?.published && currentCtrl.frames > (before.mnist_ctrl?.frames ?? 0)) {
          ctrl = currentCtrl;
        }
        if (!panels?.digit_samples?.contentRect || !dig?.published || dig.frames <= (before.digit_samples?.frames ?? 0) || gallery) return;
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
        try {
          mirror.getContext('2d').drawImage(canvas, 0, 0);
          document.body.appendChild(mirror);
        } catch (error) {
          return String(error);
        }
      });
      if (error) throw new Error(error);
    }
    return { ctrl, ...gallery };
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
  out.digitTileLabels = dig.widgets
    .filter((w) => w.kind === 'image' && w.label?.startsWith('probe_tile_'))
    .map((w) => w.label);
  out.digitTileCount = out.digitTileLabels.length;
  out.commandsQueued = ctrl.commandsQueued;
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
