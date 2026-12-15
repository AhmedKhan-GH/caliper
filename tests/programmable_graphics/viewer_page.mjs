// Browser verifier for viewer_driver.py. The app serves the instrument page in Chromium.
// In programs mode, verify the scene programs' draw state and sample ten rendered frames.
// In not-open mode, read the banner and the state of every panel.
import path from 'node:path';
import { createRequire } from 'node:module';
import { pathToFileURL } from 'node:url';

export function redactCredentials(text) {
  return text.replace(/([?&]token=)[^&#\s"'<>]+/gi, '$1[redacted]')
    .replace(/\bBearer\s+[\w-]+/gi, 'Bearer [redacted]');
}

// The WebGPU canvas keeps its texture only through the task that draws it.
// Copy the panel content after the module's frame callback in that task.
export function installPanelPixelProbe({ rectKey, tolerance }) {
  const raf = window.requestAnimationFrame.bind(window);
  const probe = document.createElement('canvas');
  const context = probe.getContext('2d', { willReadFrequently: true });
  let sample;
  let lastFrame;

  window.requestAnimationFrame = (callback) => raf((t) => {
    callback(t);
    if (!sample) return;
    const facts = window.caliperBlueprint?.debugState().page;
    const canvas = document.querySelector('#canvas');
    if (!canvas?.width || !canvas.height || !facts || facts.frames === lastFrame) return;
    lastFrame = facts.frames;
    sample(canvas, facts.panels);
  });

  const nextFrames = (count, read) => new Promise((resolve) => {
    lastFrame = window.caliperBlueprint.debugState().page.frames;
    sample = (canvas, panels) => {
      const result = read(canvas, panels);
      if (--count === 0) {
        sample = null;
        resolve(result);
      }
    };
  });

  window.__panelPixels = {
    measure: (frames, ids) => {
      const counts = {};
      return nextFrames(frames, (canvas, panels) => {
        const bounds = canvas.getBoundingClientRect();
        const sx = canvas.width / bounds.width;
        const sy = canvas.height / bounds.height;
        for (const id of ids) {
          const rect = panels?.[id]?.[rectKey];
          if (!rect) continue;
          const x = Math.max(0, Math.ceil(rect.x * sx));
          const y = Math.max(0, Math.ceil(rect.y * sy));
          const w = Math.min(canvas.width, Math.floor((rect.x + rect.w) * sx)) - x;
          const h = Math.min(canvas.height, Math.floor((rect.y + rect.h) * sy)) - y;
          if (w <= 0 || h <= 0) continue;
          probe.width = w;
          probe.height = h;
          context.drawImage(canvas, x, y, w, h, 0, 0, w, h);
          const data = context.getImageData(0, 0, w, h).data;
          // The top-left pixel gives the background color of the panel content.
          // Allow for RGBA8 quantization during drawImage color conversion.
          let pixels = 0;
          for (let i = 0; i < data.length; i += 4) {
            const delta = Math.max(Math.abs(data[i] - data[0]), Math.abs(data[i + 1] - data[1]),
              Math.abs(data[i + 2] - data[2]));
            if (delta > tolerance) pixels++;
          }
          counts[id] = Math.max(counts[id] ?? 0, pixels);
        }
        return counts;
      });
    },
    afterDraw: (read) => nextFrames(1, read),
  };
}

async function readPrograms(page, out) {
  await page.waitForFunction(() => {
    const programs = window.caliperBlueprint?.debugState().page.programs ?? [];
    return programs.length >= 2 && programs.every((p) => (p.draw?.state === 'running' && p.frames >= 1) ||
      p.draw?.state === 'stopped' || p.draw?.state === 'refused' || p.state === 'refused');
  }, null, { timeout: 120000, polling: 200 });
  out.counts = await page.evaluate(() => window.__panelPixels.measure(10, ['digits', 'matrix']));
  out.programs = await page.evaluate(() => window.caliperBlueprint.debugState().page.programs.map((p) => ({
    id: p.id, panel: p.panel, state: p.state, module: p.draw?.state, code: p.code, frames: p.frames,
  })));
}

async function readNotOpen(page, out) {
  await page.waitForFunction(() => {
    const s = window.caliperBlueprint?.debugState();
    const panels = Object.values(s?.page.panels ?? {});
    return s?.notOpen && panels.length > 0 && panels.every((p) => p.state !== null);
  }, null, { timeout: 60000, polling: 200 });
  const s = await page.evaluate(() => window.caliperBlueprint.debugState());
  out.banner = s.banner;
  out.panels = Object.entries(s.page.panels).map(([id, p]) => ({ id, state: p.state }));
}

async function main() {
  const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i > 0 ? process.argv[i + 1] : d; };
  const web = arg('web'), url = arg('url'), project = arg('project', 'webgpu'), mode = arg('mode', 'programs');
  const { chromium } = createRequire(path.join(web, 'package.json'))('@playwright/test');
  const flags = {
    webgpu: ['--enable-unsafe-webgpu', '--use-angle=metal'],
    swiftshader: ['--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU', '--use-angle=swiftshader'],
  }[project];
  const browser = await chromium.launch({ headless: true, args: flags });
  const out = { project, mode };
  let page = null;
  const lines = [];
  try {
    page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
    page.on('console', (m) => lines.push(`[${m.type()}] ${redactCredentials(m.text())}`));
    page.on('pageerror', (e) => lines.push(`[pageerror] ${redactCredentials(e.message)}`));
    await page.addInitScript(installPanelPixelProbe, { rectKey: 'sceneRect', tolerance: 1 });
    await page.goto(url);
    if (mode === 'programs') await readPrograms(page, out);
    else await readNotOpen(page, out);
  } catch (e) {
    out.error = redactCredentials(String(e));
    out.state = await page?.evaluate(() => {
      const s = window.caliperBlueprint?.debugState();
      return s ? { status: s.status, state: s.state, notOpen: s.notOpen, requests: s.requests,
        programs: s.page.programs, panels: s.page.panels } : null;
    }).catch((x) => redactCredentials(String(x)));
  } finally {
    await browser.close();
  }
  out.console = lines.slice(-20);
  console.log(JSON.stringify(out));
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) await main();
