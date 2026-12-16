// Browser verifier for viewer_driver.py. The app serves the instrument page in Chromium.
// In programs mode, verify the scene programs' draw state and compare the drawn panels with their backgrounds.
// In not-open mode, read the banner and the state of every panel.
// In session mode, read both states in the same tab. The driver sends the link
// and then the instrument change signal on standard input.
import path from 'node:path';
import { createRequire } from 'node:module';
import { createInterface } from 'node:readline';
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
      if (count === undefined || --count === 0) {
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
    afterDraw: (read) => nextFrames(undefined, read),
  };
}

// Record the adapter that creates the page module's WebGPU device.
function installAdapterProbe() {
  if (!globalThis.GPUAdapter) return;
  const requestDevice = GPUAdapter.prototype.requestDevice;
  GPUAdapter.prototype.requestDevice = async function (...args) {
    const device = await requestDevice.apply(this, args);
    const { vendor, architecture, device: id, description, isFallbackAdapter } = this.info;
    window.__viewerAdapter = { vendor, architecture, device: id, description, isFallbackAdapter };
    return device;
  };
}

async function readLinuxAdapter(page, project) {
  const adapter = await page.evaluate(() => window.__viewerAdapter ?? null);
  const hardware = project === 'webgpu';
  const matches = hardware
    ? adapter?.vendor === 'nvidia' && adapter.isFallbackAdapter === false
    : adapter?.isFallbackAdapter === true && /swiftshader/i.test(adapter.architecture);
  if (!matches) {
    const expected = hardware ? 'a hardware NVIDIA adapter' : 'the SwiftShader adapter';
    throw new Error(`Expected ${expected}, got ${JSON.stringify(adapter)}`);
  }
  return adapter;
}

async function readPrograms(page, out) {
  await page.waitForFunction(() => {
    const programs = window.caliperBlueprint?.debugState().page.programs ?? [];
    return programs.length >= 2 && programs.every((p) => (p.draw?.state === 'running' && p.frames >= 1) ||
      p.draw?.state === 'stopped' || p.draw?.state === 'refused' || p.state === 'refused');
  }, null, { timeout: 0 });
  out.programs = await page.evaluate(() => window.caliperBlueprint.debugState().page.programs.map((p) => ({
    id: p.id, panel: p.panel, state: p.state, module: p.draw?.state, code: p.code, frames: p.frames,
  })));
  // A refused or stopped program ends the wait. The driver reports its state without another draw.
  if (out.programs.every((p) => p.module === 'running')) {
    out.counts = await page.evaluate(() => window.__panelPixels.measure(undefined, ['digits', 'matrix']));
  }
}

async function readNotOpen(page, out) {
  await page.waitForFunction(() => {
    const s = window.caliperBlueprint?.debugState();
    const panels = Object.values(s?.page.panels ?? {});
    return s?.notOpen && panels.length > 0 && panels.every((p) => p.state != null);
  }, null, { timeout: 0 });
  const s = await page.evaluate(() => window.caliperBlueprint.debugState());
  if (Object.values(s.page.panels).some((p) => p.sceneRect != null) ||
      s.page.programs.some((p) => p.draw?.state === 'running')) {
    throw new Error('An offline dashboard still holds live scene output');
  }
  out.banner = s.banner;
  out.panels = Object.entries(s.page.panels).map(([id, p]) => ({ id, state: p.state }));
}

function watchSession(page) {
  const exchangeStatus = [];
  const writeCommands = new Set();
  let snapshots = 0;
  page.on('request', (request) => {
    const path = new URL(request.url()).pathname;
    if (request.method() !== 'POST' || !path.startsWith('/v0/commands/')) return;
    const command = path.slice('/v0/commands/'.length);
    if (command !== 'page.snapshot') writeCommands.add(command);
  });
  page.on('response', (response) => {
    const request = response.request();
    if (request.method() !== 'POST') return;
    const path = new URL(response.url()).pathname;
    if (path === '/v0/session') exchangeStatus.push(response.status());
    if (path === '/v0/commands/page.snapshot' && response.status() === 200 &&
        request.headers()['x-caliper-origin'] === 'ui') snapshots++;
  });
  return async (instrument, openInApp) => {
    const facts = await page.evaluate(() => {
      const s = window.caliperBlueprint.debugState();
      return {
        linkRemoved: !new URLSearchParams(location.search).has('token'),
        connected: s.status === 'connected' && s.answer === 'ok',
        instrument: s.instrument,
        openInApp: s.openInApp,
      };
    });
    if (exchangeStatus.length !== 1 || exchangeStatus[0] !== 200 || !facts.linkRemoved || !snapshots) {
      throw new Error('Open in Browser did not exchange the launch code for a live browser session');
    }
    if (!facts.connected || facts.instrument !== instrument || facts.openInApp !== openInApp) {
      throw new Error('The browser session did not stay connected to the requested instrument');
    }
    if (writeCommands.size) throw new Error('The read-only browser session sent another command');
    return { ...facts, exchangeStatus: exchangeStatus[0], snapshots };
  };
}

function waitForStoppedPage(page) {
  return page.waitForFunction(() => {
    const notice = document.querySelector('#notice');
    // A visible notice with its status hidden means the page stopped reading snapshots.
    if (notice && !notice.hidden && document.querySelector('#status')?.hidden) {
      throw new Error(`The instrument page reported ${document.querySelector('#heading')?.textContent}`);
    }
  }, null, { timeout: 0 });
}

async function main() {
  const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i > 0 ? process.argv[i + 1] : d; };
  const web = arg('web'), project = arg('project', 'webgpu'), mode = arg('mode', 'programs');
  const session = process.argv.includes('--session');
  const linux = process.platform === 'linux';
  const { chromium } = createRequire(path.join(web, 'package.json'))('@playwright/test');
  const flags = {
    webgpu: linux
      ? ['--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU', '--use-angle=vulkan', '--disable-vulkan-surface']
      : ['--enable-unsafe-webgpu', '--use-angle=metal'],
    swiftshader: ['--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU', '--use-angle=swiftshader',
      ...(linux ? ['--use-webgpu-adapter=swiftshader'] : [])],
  }[project];
  const input = arg('url') ? null : createInterface({ input: process.stdin, crlfDelay: Infinity });
  const messages = input?.[Symbol.asyncIterator]();
  const emit = (result) => console.log(JSON.stringify(result));
  const out = { project, mode };
  let browser = null;
  let page = null;
  let result = out;
  const lines = [];
  try {
    const url = arg('url') ?? (await messages.next()).value;
    if (!url) throw new Error('The driver did not send the instrument link');
    const instrument = new URL(url).searchParams.get('instrument');
    browser = await chromium.launch({ headless: true, args: flags, timeout: 0 });
    page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
    const verifySession = session ? watchSession(page) : null;
    page.on('console', (m) => lines.push(`[${m.type()}] ${redactCredentials(m.text())}`));
    page.on('pageerror', (e) => lines.push(`[pageerror] ${redactCredentials(e.message)}`));
    await page.addInitScript(installPanelPixelProbe, { rectKey: 'sceneRect', tolerance: 1 });
    if (linux && mode !== 'not-open') await page.addInitScript(installAdapterProbe);
    const stopped = waitForStoppedPage(page);
    const verify = (operation) => Promise.race([operation, stopped]);
    const response = await verify(page.goto(url, { timeout: 0 }));
    if (!response?.ok()) throw new Error('The browser could not load the instrument page');
    if (mode === 'not-open') {
      await verify(readNotOpen(page, out));
    } else {
      await verify(readPrograms(page, out));
      if (linux) out.adapter = await verify(readLinuxAdapter(page, project));
      if (verifySession) out.session = await verify(verifySession(instrument, true));
      if (mode === 'session') {
        emit({ ...out, console: lines.slice(-20) });
        result = { project, mode: 'not-open' };
        if ((await verify(messages.next())).value !== 'not-open') return;
        await verify(readNotOpen(page, result));
        result.session = await verify(verifySession(instrument, false));
        if (result.session.snapshots <= out.session.snapshots) {
          throw new Error('The open browser session did not read another snapshot');
        }
      }
    }
  } catch (e) {
    result.error = redactCredentials(String(e));
    result.state = await page?.evaluate(() => {
      const s = window.caliperBlueprint?.debugState();
      return s ? { status: s.status, state: s.state, notOpen: s.notOpen, requests: s.requests,
        programs: s.page.programs, panels: s.page.panels } : null;
    }).catch((x) => redactCredentials(String(x)));
  } finally {
    input?.close();
    await browser?.close();
  }
  emit({ ...result, console: lines.slice(-20) });
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) await main();
