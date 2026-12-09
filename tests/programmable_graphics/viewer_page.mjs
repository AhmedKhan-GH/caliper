// The browser's side of tests/programmable_graphics/viewer_driver.py: opens the real blueprint page of the
// hidden app in headless Chromium and prints one JSON line of what the page drew.
//
// viewer_driver.py supplies the panel checks in programs mode.
//
// Mode programs: wait for both fresh mounts to draw with the inputs from the paused MNIST run.
// Count pixels in the task that draws the module's canvas, while its WebGPU texture is valid.
// Mode not-open: waits for the page's banner and its panels' states. Waits on published state only.
import path from 'node:path';
import { createRequire } from 'node:module';

const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i > 0 ? process.argv[i + 1] : d; };
const web = arg('web'), url = arg('url'), project = arg('project', 'webgpu'), mode = arg('mode', 'programs');
const checks = mode === 'programs' ? JSON.parse(arg('checks')) : null;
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
  page.on('console', (m) => lines.push(`[${m.type()}] ${m.text()}`));
  page.on('pageerror', (e) => lines.push(`[pageerror] ${e.message}`));
  if (checks) {
    await page.addInitScript(({ panels }) => {
      const original = window.requestAnimationFrame.bind(window);
      const probe = document.createElement('canvas');
      const g = probe.getContext('2d', { willReadFrequently: true });
      const accepted = new WeakMap();
      const samples = new WeakMap();
      const mountsOf = () => window.caliperBlueprint?.programs?.mounts;
      const versionOf = (r) => `${r.step}:${r.version}`;
      // Observe feeds before the page starts. Keep the full set for each mount, including
      // earlier versions that a same-step replacement would remove from its version map.
      Object.defineProperty(window, 'caliperBlueprint', {
        configurable: true,
        set(blueprint) {
          Object.defineProperty(window, 'caliperBlueprint', {
            value: blueprint, configurable: true, enumerable: true, writable: true,
          });
          const feed = blueprint.programs.feed;
          blueprint.programs.feed = function (mount) {
            const handle = mount.handle;
            const check = panels[mount.panel];
            if (handle && check && !accepted.has(handle)) {
              const versions = new Set();
              accepted.set(handle, versions);
              const feedResource = handle.feedResource;
              handle.feedResource = function (resource, bytes) {
                const ok = feedResource.call(this, resource, bytes);
                if (ok && resource.program === check.program && resource.resource === check.resource)
                  versions.add(versionOf(resource));
                return ok;
              };
            }
            return feed.call(this, mount);
          };
        },
      });
      const programOf = (stats, program) => JSON.parse(stats.programs ?? '[]').find((p) => p.id === program);
      const inputOf = (mount, check) => {
        const versions = accepted.get(mount.handle);
        // The paused run supplies one version of this required draw input to the fresh mount.
        // Both programs need it to draw. A later labels step cannot identify this input.
        if (versions?.size !== 1) return null;
        const source = mount.programs.find((p) => p.id === check.program && p.run_attached);
        return source?.resources.find((r) => r.resource === check.resource && r.step >= check.step &&
          r.version && versions.has(versionOf(r)));
      };
      window.__viewerSamples = () => {
        const frames = {};
        const mounts = mountsOf();
        for (const [panel, check] of Object.entries(panels)) {
          const mount = mounts?.get(panel);
          const sample = samples.get(mount?.handle);
          if (sample && inputOf(mount, check)) frames[panel] = sample;
        }
        return frames;
      };
      window.requestAnimationFrame = (cb) => original((t) => {
        const mounts = mountsOf();
        const observed = [];
        for (const [panel, check] of Object.entries(panels)) {
          const mount = mounts?.get(panel);
          const handle = mount?.handle;
          if (!handle?.canvas.width || !handle.canvas.height) continue;
          const resource = inputOf(mount, check);
          if (!resource) continue;
          const stats = handle.stats;
          observed.push({ panel, check, mount, handle, resource, moduleFrames: stats.frames ?? 0,
            previousFrames: programOf(stats, check.program)?.frames ?? 0 });
        }
        cb(t);
        for (const { panel, check, mount, handle, resource, moduleFrames, previousFrames } of observed) {
          if (mounts.get(panel) !== mount || mount.handle !== handle || inputOf(mount, check) !== resource) continue;
          const stats = handle.stats;
          const drawn = programOf(stats, check.program);
          if (!(stats.frames > moduleFrames) || drawn?.state !== 'running' || drawn.panel !== panel ||
              !(drawn.frames > previousFrames) || !drawn.draws) continue;

          const canvas = handle.canvas;
          probe.width = canvas.width;
          probe.height = canvas.height;
          g.drawImage(canvas, 0, 0);
          const data = g.getImageData(0, 0, canvas.width, canvas.height).data;
          // Use the top-left pixel as the background, with one unit for color conversion.
          let pixels = 0;
          for (let i = 0; i < data.length; i += 4)
            if (Math.max(Math.abs(data[i] - data[0]), Math.abs(data[i + 1] - data[1]), Math.abs(data[i + 2] - data[2])) > 1)
              pixels++;
          if (pixels > (samples.get(handle)?.pixels ?? 0)) {
            samples.set(handle, {
              pixels, adapter: stats.adapter, program: drawn.id, frames: drawn.frames, previousFrames, resource,
            });
          }
        }
      });
    }, checks);
  }
  await page.goto(url);
  if (mode === 'programs') {
    await page.waitForFunction(({ panels, minPixels }) => {
      const s = window.caliperBlueprint?.debugState();
      const ids = Object.keys(panels);
      const frames = window.__viewerSamples();
      return ids.every((id) => frames[id]?.pixels >= minPixels) || ids.some((id) => {
        const mount = s?.programs[id];
        return mount?.failed || mount?.programs.some((p) => p.module === 'stopped' || p.module === 'refused');
      });
    }, checks, { timeout: 120000, polling: 200 }); // hang guard
    out.frames = await page.evaluate(() => window.__viewerSamples());
    const s = await page.evaluate(() => window.caliperBlueprint.debugState());
    out.programs = Object.fromEntries(Object.entries(s.programs).map(([id, m]) => [id, {
      mounted: m.mounted, failed: m.failed, programs: m.programs.map((p) => ({ id: p.id, state: p.state, module: p.module, code: p.code, frames: p.frames })),
    }]));
  } else {
    await page.waitForFunction(() => {
      const s = window.caliperBlueprint?.debugState();
      return s && s.notOpen && s.panels.length >= 2 && s.panels.every((p) => p.state !== null);
    }, null, { timeout: 60000, polling: 200 }); // hang guard
    const s = await page.evaluate(() => window.caliperBlueprint.debugState());
    out.banner = s.banner;
    out.panels = s.panels.map((p) => ({ id: p.id, state: p.state }));
  }
  out.console = lines.slice(-20);
} catch (e) {
  out.error = String(e);
  // What the page shows when the wait ends without its state: its panels, programs and requests.
  out.state = await page?.evaluate(() => {
    const s = window.caliperBlueprint?.debugState();
    return s ? { status: s.status, state: s.state, notOpen: s.notOpen, requests: s.requests, programs: s.programs,
      coverage: Object.fromEntries(Object.entries(window.__viewerSamples?.() ?? {}).map(([id, sample]) => [id, sample.pixels])),
      panels: s.panels.map((p) => [p.id, p.drawn, p.state]) } : null;
  }).catch((x) => String(x));
  out.console = lines.slice(-20);
} finally {
  await browser.close();
}
console.log(JSON.stringify(out));
