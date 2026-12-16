// Browser WebAudio playback, /v0/audio binary delivery, Luau audio.* bridge,
// and bidirectional cursor sync verification (M33 Audio Playback).
//
// Self-contained: generates synthetic float32 PCM in memory (zero external model
// weights) and serves blueprint.html + caliper-views.wasm through Playwright routing.
// Uses real Playwright mouse clicks so AudioContext unlocks via user activation
// across swiftshader, webgpu, and the dedicated audio project.

import { test, expect, type Page, type Route } from '@playwright/test';
import fs from 'node:fs';
import path from 'node:path';
import { ORIGIN, TOKEN, VIEWS_FILES, ready, type Json } from './blueprint-mock.js';
import { appSideMissing, REPO, WEB } from './util.js';

const WASM = process.env.CALIPER_WASM_DIR ?? path.join(REPO, 'python', 'caliper', '_web');
const WAIT_MS = 90_000;

interface AudioRequestRecord {
  url: string;
  source: string | null;
  step: string | null;
  authorization: string | undefined;
}

interface SyntheticClip {
  source: string;
  step: number;
  generation: number;
  sampleRate: number;
  channels: number;
  frames: number;
  pcm: Float32Array;
}

interface UiWidget {
  kind: string;
  label: string;
  rect: [number, number, number, number];
}

interface UiStats {
  id: string;
  state: string;
  code: string;
  message: string;
  line: number;
  frames: number;
  errorCard: boolean;
  canvasPrimitivesDrawn?: number;
  stateValues: Record<string, unknown>;
  cursorState?: {
    step: number;
    first: number;
    latest: number;
    live: boolean;
    playing: boolean;
    speed: number;
    has_history: boolean;
    steps: number[];
  };
  widgets: UiWidget[];
}

function makeQuietSinePcm(frames: number, channels: number, sampleRate: number, freqHz: number): Float32Array {
  const out = new Float32Array(frames * channels);
  for (let i = 0; i < frames; i++) {
    const sample = 0.0005 * Math.sin((2 * Math.PI * freqHz * i) / sampleRate);
    for (let c = 0; c < channels; c++) {
      out[i * channels + c] = c === 0 ? sample : -sample;
    }
  }
  return out;
}

function makeWaveformEnvelope(bins: number, seed: number): number[] {
  const out: number[] = [];
  for (let i = 0; i < bins; i++) {
    const t = i / Math.max(1, bins - 1);
    out.push(0.15 + 0.75 * Math.abs(Math.sin(t * Math.PI * (3 + seed))));
  }
  return out;
}

const OFF_BY_DEFAULT_PROBE_SCRIPT = `--!strict
local last_type: string = ""

return {
    draw = function(_ctx: UiContext): ()
        local g: any = _G
        local audio_type: string = type(g["audio"])
        if audio_type ~= last_type then
            last_type = audio_type
            state.set("audio_type", audio_type)
        end
        ui.text("Audio Global: " .. audio_type)
    end,
}
`;

const SPEECH_STAGE_SCRIPT = `--!strict
local last_playing: boolean? = nil
local last_pos_ms: number = -1
local last_dur_ms: number = -1
local last_rate: number = -1
local last_ch: number = -1
local last_live: boolean? = nil
local last_step: number = -1

return {
    draw = function(_ctx: UiContext): ()
        local dur: number = audio.duration("speech_audio")
        local sr: number = audio.sample_rate("speech_audio")
        local ch_count: number = audio.channels("speech_audio")
        local is_playing: boolean = audio.playing()
        local pos: number = audio.position()
        local cur = cursor.get()

        ui.row(function(): ()
            if ui.button(if is_playing then "Pause" else "Play") then
                if is_playing then
                    audio.pause()
                else
                    audio.play("speech_audio")
                end
                is_playing = audio.playing()
                pos = audio.position()
            end
            if ui.button("Step 1") then
                cursor.set(1)
            end
            if ui.button("Step 2") then
                cursor.set(2)
            end
        end)

        ui.text_mono(string.format("pos=%.3f / %.3f s  sr=%d  ch=%d  step=%d  live=%s",
            pos, dur, sr, ch_count, cur.step, if cur.live then "true" else "false"))

        local avail_w, _avail_h = ui.avail_size()
        local cw: number = math.max(360.0, avail_w)
        local ch: number = 180.0
        local _inp = canvas.begin("speech_timeline", cw, ch)
        canvas.rect_filled(0.0, 0.0, cw, ch, theme.deep)

        local track_x0: number = 24.0
        local track_x1: number = cw - 24.0
        local track_w: number = math.max(100.0, track_x1 - track_x0)
        local wave_top: number = 16.0
        local wave_h: number = 52.0
        local mel_top: number = 76.0
        local mel_h: number = 42.0
        local track_y: number = 148.0

        local frac: number = if dur > 0.0 then math.clamp(pos / dur, 0.0, 1.0) else 0.0
        local handle_x: number = track_x0 + frac * track_w

        canvas.rect_filled(track_x0 - 12.0, wave_top, track_w + 24.0, ch - wave_top - 8.0,
            theme.with_alpha(theme.deep, 0), { id = "time_cursor" })
        local next_x, _next_y, drag = canvas.drag("time_cursor", handle_x, track_y, {
            axis = "x",
            min_x = track_x0,
            max_x = track_x1,
            radius = 24.0,
        })
        if drag.changed and dur > 0.0 then
            local target_frac: number = math.clamp((next_x - track_x0) / track_w, 0.0, 1.0)
            audio.seek(target_frac * dur)
            pos = audio.position()
            frac = math.clamp(pos / dur, 0.0, 1.0)
            handle_x = track_x0 + frac * track_w
        end

        -- Waveform envelope lane
        canvas.rect_filled(track_x0, wave_top, track_w, wave_h, theme.ground)
        local wave = sources.tensor("waveform")
        if wave ~= nil and #wave.values > 0 then
            local n: number = #wave.values
            local mid_y: number = wave_top + wave_h * 0.5
            for i = 1, n do
                local amp: number = math.clamp(wave.values[i], 0.0, 1.0) * (wave_h * 0.44)
                local bx: number = track_x0 + ((i - 1) / math.max(1, n - 1)) * track_w
                canvas.line(bx, mid_y - amp, bx, mid_y + amp, theme.accent, 2.0)
            end
        end

        -- Spectrogram lane
        canvas.rect_filled(track_x0, mel_top, track_w, mel_h, theme.ground)
        for i = 0, 15 do
            local sx: number = track_x0 + (i / 16.0) * track_w
            canvas.rect_filled(sx, mel_top + 2.0, track_w / 16.0 - 1.0, mel_h - 4.0,
                theme.colormap("magma", i / 15.0))
        end

        -- Synchronized vertical playhead and scrub rail
        canvas.line(handle_x, wave_top, handle_x, mel_top + mel_h, theme.text, 2.0)
        canvas.line(track_x0, track_y, track_x1, track_y, theme.rule, 4.0)
        canvas.line(track_x0, track_y, handle_x, track_y, theme.accent, 4.0)
        canvas.circle_filled(handle_x, track_y, if drag.active then 11.0 else 9.0, theme.accent)
        canvas.finish()

        -- Mirror playback and cursor diagnostics into local state only on transitions.
        local pos_ms: number = math.floor(pos * 1000.0 + 0.5)
        local dur_ms: number = math.floor(dur * 1000.0 + 0.5)
        if is_playing ~= last_playing then
            last_playing = is_playing
            state.set("audio_playing", is_playing)
        end
        if pos_ms ~= last_pos_ms then
            last_pos_ms = pos_ms
            state.set("audio_pos", pos)
        end
        if dur_ms ~= last_dur_ms then
            last_dur_ms = dur_ms
            state.set("audio_duration", dur)
        end
        if sr ~= last_rate then
            last_rate = sr
            state.set("audio_rate", sr)
        end
        if ch_count ~= last_ch then
            last_ch = ch_count
            state.set("audio_channels", ch_count)
        end
        if cur.live ~= last_live then
            last_live = cur.live
            state.set("cursor_live", cur.live)
        end
        if cur.step ~= last_step then
            last_step = cur.step
            state.set("cursor_step", cur.step)
        end
    end,
}
`;

interface AudioMockHarness {
  audioRequests: AudioRequestRecord[];
  setAvailableSteps(steps: number[]): void;
}

async function installAudioContextCounter(page: Page): Promise<void> {
  await page.addInitScript(() => {
    const w = window as unknown as {
      __caliperAudioContextCount: number;
      AudioContext?: typeof AudioContext;
      webkitAudioContext?: typeof AudioContext;
    };
    w.__caliperAudioContextCount = 0;
    const NativeCtx = w.AudioContext ?? w.webkitAudioContext;
    if (typeof NativeCtx === 'function') {
      const Wrapped = new Proxy(NativeCtx, {
        construct(target, args, newTarget) {
          w.__caliperAudioContextCount++;
          return Reflect.construct(target, args, newTarget);
        },
      });
      w.AudioContext = Wrapped;
      if (w.webkitAudioContext) w.webkitAudioContext = Wrapped;
    }
  });
}

async function audioContextCount(page: Page): Promise<number> {
  return page.evaluate(() => (window as unknown as { __caliperAudioContextCount?: number }).__caliperAudioContextCount ?? 0);
}

async function mockAudioApp(
  page: Page,
  opts: {
    instrumentId: string;
    panelId: string;
    script: string;
    sessionAudio: boolean;
    clips: SyntheticClip[];
    initialSteps?: number[];
  },
): Promise<AudioMockHarness> {
  const html = fs.readFileSync(path.join(WEB, 'dist', 'blueprint.html'), 'utf8');
  const audioRequests: AudioRequestRecord[] = [];
  const clipsByStep = new Map<number, SyntheticClip>();
  for (const clip of opts.clips) clipsByStep.set(clip.step, clip);

  let availableSteps = opts.initialSteps ? [...opts.initialSteps] : opts.clips.map((c) => c.step);
  const blueprint: Json = {
    caliper_blueprint: 4,
    instrument: { title: 'Speech Stage' },
    source: [
      { id: 'speech_audio', catalog: 'live:speech_audio' },
      { id: 'waveform', catalog: 'live:waveform' },
    ],
    panel: [{
      id: opts.panelId,
      primitive: 'ui',
      title: 'Speech Stage',
      bind: { speech_audio: 'speech_audio', waveform: 'waveform' },
    }],
    layout: opts.panelId,
  };

  await page.route(`${ORIGIN}/**`, async (route: Route) => {
    const req = route.request();
    const url = new URL(req.url());

    if (req.method() === 'GET' && url.pathname === '/v0/blueprint') {
      await route.fulfill({
        status: 200,
        contentType: 'text/html; charset=utf-8',
        body: html,
        headers: {
          'Content-Security-Policy':
            "default-src 'none'; script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval'; " +
            "style-src 'unsafe-inline'; font-src data:; img-src data: blob:; connect-src 'self'; " +
            "base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
        },
      });
      return;
    }

    const asset = /^\/v0\/blueprint\/([a-z-]+\.(?:js|wasm))$/.exec(url.pathname);
    if (req.method() === 'GET' && asset && VIEWS_FILES.includes(asset[1])) {
      if (url.searchParams.get('token') !== TOKEN || !fs.existsSync(path.join(WASM, asset[1]))) {
        await route.fulfill({ status: 404, contentType: 'application/json', body: '{"error":"no such file"}' });
        return;
      }
      await route.fulfill({
        status: 200,
        contentType: asset[1].endsWith('.wasm') ? 'application/wasm' : 'text/javascript',
        body: fs.readFileSync(path.join(WASM, asset[1])),
      });
      return;
    }

    if (req.method() === 'POST' && url.pathname === '/v0/session') {
      const authorized = req.headers()['authorization'] === `Bearer ${TOKEN}`;
      if (!authorized) {
        await route.fulfill({ status: 401, contentType: 'application/json', body: '{"error":"unauthorized"}' });
        return;
      }
      const body = opts.sessionAudio ? '{"origin":"viewer","audio":true}' : '{"origin":"viewer"}';
      await route.fulfill({ status: 200, contentType: 'application/json', body });
      return;
    }

    if (req.method() === 'GET' && url.pathname === '/v0/audio') {
      const source = url.searchParams.get('source');
      const stepRaw = url.searchParams.get('step');
      const authorization = req.headers()['authorization'];
      audioRequests.push({ url: req.url(), source, step: stepRaw, authorization });

      if (!opts.sessionAudio) {
        await route.fulfill({ status: 404, contentType: 'application/json', body: '{"error":"audio disabled"}' });
        return;
      }
      if (authorization !== `Bearer ${TOKEN}`) {
        await route.fulfill({ status: 401, contentType: 'application/json', body: '{"error":"unauthorized"}' });
        return;
      }
      const stepNum = stepRaw !== null && /^\d+$/.test(stepRaw) ? Number(stepRaw) : -1;
      const clip = clipsByStep.get(stepNum);
      if (!clip || clip.source !== source) {
        await route.fulfill({ status: 404, contentType: 'application/json', body: '{"error":"clip not found"}' });
        return;
      }
      const bytes = Buffer.from(clip.pcm.buffer, clip.pcm.byteOffset, clip.pcm.byteLength);
      await route.fulfill({
        status: 200,
        contentType: 'application/octet-stream',
        body: bytes,
        headers: {
          'Cache-Control': 'no-store',
          'X-Caliper-Sample-Rate': String(clip.sampleRate),
          'X-Caliper-Channels': String(clip.channels),
          'X-Caliper-Frames': String(clip.frames),
          'X-Caliper-Step': String(clip.step),
        },
      });
      return;
    }

    const cmdMatch = /^\/v0\/commands\/([a-z.]+)$/.exec(url.pathname);
    if (req.method() !== 'POST' || !cmdMatch) {
      await route.fulfill({ status: 404, contentType: 'application/json', body: '{"error":"no such endpoint"}' });
      return;
    }
    if (req.headers()['authorization'] !== `Bearer ${TOKEN}`) {
      await route.fulfill({ status: 401, contentType: 'application/json', body: '{"error":"unauthorized"}' });
      return;
    }

    const cmdName = cmdMatch[1];
    const args = JSON.parse(req.postData() ?? '{}') as Json;
    const ok = (result: Json) => route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({ id: 'api-audio', ok: true, result }),
    });

    if (cmdName === 'blueprint.get') {
      await ok({
        id: opts.instrumentId,
        path: `instruments/${opts.instrumentId}/${opts.instrumentId}.blueprint.toml`,
        dirty: false,
        text: JSON.stringify(blueprint),
        json: blueprint,
      });
      return;
    }

    if (cmdName === 'panel.data') {
      const firstStep = availableSteps[0] ?? 1;
      const latestStep = availableSteps[availableSteps.length - 1] ?? 1;
      const requested = typeof args.cursor_step === 'number' ? args.cursor_step : latestStep;
      const clip = clipsByStep.get(requested) ?? clipsByStep.get(latestStep)!;
      const version = `step-${clip.step}-hist-${availableSteps.join(',')}`;
      if (args.known === version) {
        await ok({
          panel: opts.panelId,
          primitive: 'ui',
          version,
          unchanged: true,
          error: null,
          state: null,
          bounds: [],
          data: null,
        });
        return;
      }

      const audioSources: Record<string, Json> = {
        speech_audio: {
          source: clip.source,
          slot: 'speech_audio',
          sample_rate: clip.sampleRate,
          channels: clip.channels,
          frames: clip.frames,
          duration_s: clip.frames / clip.sampleRate,
          step: clip.step,
          generation: clip.generation,
        },
      };

      const panelPayload = ready(opts.panelId, 'ui', {
        bound_sources: [
          { source: clip.source, slot: 'speech_audio', state: 'ready', step: clip.step },
          { source: 'waveform', slot: 'waveform', state: 'ready', step: clip.step },
        ],
        series: {},
        tensors: {
          waveform: {
            shape: [32],
            dtype: 'f32',
            generation: clip.generation,
            values: makeWaveformEnvelope(32, clip.step),
            truncated: false,
          },
        },
        tables: {},
        states: {},
        step: clip.step,
        cursor_info: {
          step: clip.step,
          first: firstStep,
          latest: latestStep,
          live: args.cursor_step == null,
          playing: false,
          speed: 10,
          has_history: true,
          steps: [...availableSteps],
        },
        audio_sources: audioSources,
        ui_piece: {
          id: `${opts.panelId}_prog`,
          title: 'Speech Stage',
          piece: {
            name: 'speech_stage',
            version: 2,
            from: 'inline',
            hash: 'sha256:' + 'a'.repeat(64),
          },
          state: 'ready',
          error: null,
          frame_ms: 16.0,
          params: {},
          source: opts.script,
        },
      }, version);
      await ok(panelPayload);
      return;
    }

    await route.fulfill({ status: 403, contentType: 'application/json', body: '{"error":"forbidden"}' });
  });

  return {
    audioRequests,
    setAvailableSteps(steps: number[]) {
      availableSteps = [...steps];
    },
  };
}

async function waitUiStats(
  page: Page,
  panelId: string,
  predicate: (stats: UiStats) => boolean,
  consoleLines: string[],
  timeout = WAIT_MS,
): Promise<UiStats> {
  const start = Date.now();
  while (Date.now() - start < timeout) {
    const stats = await page.evaluate((id) => {
      const bp = (window as unknown as { caliperBlueprint?: { debugState(): { uiPieces?: Record<string, { stats?: UiStats }> } } }).caliperBlueprint;
      return bp?.debugState()?.uiPieces?.[id]?.stats ?? null;
    }, panelId);
    if (stats && predicate(stats)) return stats;
    await page.waitForTimeout(50);
  }
  const diag = await page.evaluate(() =>
    (window as unknown as { caliperBlueprint?: { debugState(): unknown } }).caliperBlueprint?.debugState?.() ?? null,
  ).catch(() => null);
  throw new Error(
    `Timed out waiting for UI stats on ${panelId}; state=${JSON.stringify(diag)?.slice(0, 2000)}; console=${consoleLines.slice(-15).join(' | ')}`,
  );
}

async function canvasOrigin(page: Page, panelId: string): Promise<{ left: number; top: number }> {
  return page.evaluate((id) => {
    const bp = (window as unknown as { caliperBlueprint: { uiPieces: { canvasOf(p: string): HTMLCanvasElement | null } } }).caliperBlueprint;
    const canvas = bp.uiPieces.canvasOf(id);
    if (!canvas) throw new Error(`Missing canvas for panel ${id}`);
    const r = canvas.getBoundingClientRect();
    return { left: r.left, top: r.top };
  }, panelId);
}

async function pacedButtonClick(page: Page, panelId: string, label: string, consoleLines: string[]): Promise<UiStats> {
  const before = await waitUiStats(
    page,
    panelId,
    (s) => s.state === 'ready' && s.widgets.some((w) => w.kind === 'button' && w.label === label),
    consoleLines,
  );
  const btn = before.widgets.find((w) => w.kind === 'button' && w.label === label)!;
  const box = await canvasOrigin(page, panelId);
  const x = box.left + btn.rect[0] + btn.rect[2] * 0.5;
  const y = box.top + btn.rect[1] + btn.rect[3] * 0.5;

  await page.mouse.move(x, y);
  const hovered = await waitUiStats(page, panelId, (s) => s.frames > before.frames, consoleLines);
  await page.mouse.down();
  const pressed = await waitUiStats(page, panelId, (s) => s.frames > hovered.frames, consoleLines);
  await page.mouse.up();
  return waitUiStats(page, panelId, (s) => s.frames > pressed.frames, consoleLines);
}

test.describe('browser WebAudio playback and Luau audio bridge', () => {
  test('off-by-default isolation blocks AudioContext, /v0/audio, and Luau audio global unless both gates hold', async ({ page }, info) => {
    test.setTimeout(120_000);
    const hasWasm = VIEWS_FILES.every((f) => fs.existsSync(path.join(WASM, f)));
    if (info.project.name !== 'canvas2d' && !hasWasm) {
      appSideMissing(info, `needs the WebAssembly views in ${WASM}`);
    }

    const clip1: SyntheticClip = {
      source: 'speech_audio',
      step: 1,
      generation: 1,
      sampleRate: 16000,
      channels: 1,
      frames: 16000,
      pcm: makeQuietSinePcm(16000, 1, 16000, 440),
    };

    const cases = [
      { label: 'query omitted while session audio=true', queryAudio: false, sessionAudio: true },
      { label: 'session audio omitted while ?audio=1 present', queryAudio: true, sessionAudio: false },
    ];

    await installAudioContextCounter(page);

    for (const c of cases) {
      const pageErrors: string[] = [];
      const consoleLines: string[] = [];
      page.removeAllListeners('pageerror');
      page.removeAllListeners('console');
      page.on('pageerror', (e) => pageErrors.push(e.message));
      page.on('console', (m) => consoleLines.push(`[${m.type()}] ${m.text()}`));

      const harness = await mockAudioApp(page, {
        instrumentId: 'speech_off',
        panelId: 'speech',
        script: OFF_BY_DEFAULT_PROBE_SCRIPT,
        sessionAudio: c.sessionAudio,
        clips: [clip1],
      });

      const query = c.queryAudio
        ? `?token=${TOKEN}&instrument=speech_off&audio=1`
        : `?token=${TOKEN}&instrument=speech_off`;
      await page.goto(`${ORIGIN}/v0/blueprint${query}`);

      if (info.project.name === 'canvas2d') {
        await page.waitForFunction(() => {
          const s = (window as unknown as { caliperBlueprint?: { debugState(): { panels: { state: string | null }[] } } }).caliperBlueprint?.debugState();
          return s?.panels?.[0]?.state === 'WebGPU unavailable';
        }, null, { timeout: 15_000 });
      } else {
        const stats = await waitUiStats(
          page,
          'speech',
          (s) => s.frames >= 2 && s.state === 'ready' && typeof s.stateValues.audio_type === 'string',
          consoleLines,
        );
        expect(stats.errorCard, c.label).toBe(false);
        expect(stats.stateValues.audio_type, c.label).toBe('nil');
      }

      const audioState = await page.evaluate(() =>
        (window as unknown as { caliperBlueprint: { debugState(): { audio: unknown } } }).caliperBlueprint.debugState().audio,
      );
      expect(audioState, c.label).toBeNull();
      expect(harness.audioRequests, c.label).toEqual([]);
      expect(await audioContextCount(page), c.label).toBe(0);
      expect(pageErrors, c.label).toEqual([]);

      await page.unroute(`${ORIGIN}/**`);
    }
  });

  test('Audio Seeks Across Browser Slices and Stop', async ({ page }, info) => {
    test.skip(info.project.name === 'canvas2d', 'UI pieces draw with WebGPU');
    if (!VIEWS_FILES.every((f) => fs.existsSync(path.join(WASM, f)))) {
      appSideMissing(info, `needs the WebAssembly views in ${WASM}`);
    }
    test.setTimeout(120_000);
    const consoleLines: string[] = [];
    page.on('console', (m) => consoleLines.push(m.text()));
    // Cross the synchronous VM step guard after the first seek. Stop the next draw mid-seek.
    const script = `--!strict
local sent = false
return { draw = function(_ctx: UiContext): ()
    ui.button("Speech")
    if audio.duration("speech_audio") == 0 then return end
    if sent then
        audio.seek(0.75)
        while true do end
    end
    audio.seek(0.25)
    local total = 0
    for _i = 1, 16000001 do total += 1 end
    state.set("iterations", total)
    state.set("seek_position", audio.position())
    sent = true
end }
`;
    await mockAudioApp(page, {
      instrumentId: 'audio_slices', panelId: 'speech', script, sessionAudio: true,
      clips: [{ source: 'speech_audio', step: 1, generation: 1, sampleRate: 16000,
        channels: 1, frames: 16000, pcm: makeQuietSinePcm(16000, 1, 16000, 440) }],
      initialSteps: [1],
    });
    await page.goto(`${ORIGIN}/v0/blueprint?token=${TOKEN}&instrument=audio_slices&audio=1`);
    const held = await waitUiStats(page, 'speech',
      (s) => s.state === 'held' && s.stateValues.iterations === 16_000_001, consoleLines);
    expect(held.stateValues.seek_position).toBe(0.25);
    const position = () => page.evaluate(() =>
      (window as unknown as { caliperBlueprint: { debugState(): { audio: { position_s: number } } } })
        .caliperBlueprint.debugState().audio.position_s,
    );
    expect(await position()).toBe(0.25);

    const stop = held.widgets.find((w) => w.kind === 'button' && w.label === 'Stop');
    expect(stop).toBeDefined();
    const [x, y, w, h] = stop!.rect;
    const box = await canvasOrigin(page, 'speech');
    const nextFrame = () => page.evaluate(() => new Promise<void>((done) => {
      requestAnimationFrame(() => requestAnimationFrame(() => done()));
    }));
    await page.mouse.move(box.left + x + w / 2, box.top + y + h / 2);
    await nextFrame();
    await page.mouse.down();
    await nextFrame();
    await page.mouse.up();
    await waitUiStats(page, 'speech', (s) => s.state === 'stopped', consoleLines);
    expect(await position()).toBe(0.25);
  });

  test('enabled playback fetches Bearer /v0/audio, advances playhead monotonically, pins live cursor, scrubs via canvas.drag, pauses, and resets on step change', async ({ page }, info) => {
    test.skip(info.project.name === 'canvas2d', 'UI pieces draw with WebGPU');
    if (!VIEWS_FILES.every((f) => fs.existsSync(path.join(WASM, f)))) {
      appSideMissing(info, `needs the WebAssembly views in ${WASM}`);
    }
    test.setTimeout(120_000);

    const pageErrors: string[] = [];
    const consoleLines: string[] = [];
    page.on('pageerror', (e) => pageErrors.push(e.message));
    page.on('console', (m) => consoleLines.push(`[${m.type()}] ${m.text()}`));

    const clip1: SyntheticClip = {
      source: 'speech_audio',
      step: 1,
      generation: 1,
      sampleRate: 16000,
      channels: 1,
      frames: 48000, // 3.0 s
      pcm: makeQuietSinePcm(48000, 1, 16000, 440),
    };
    const clip2: SyntheticClip = {
      source: 'speech_audio',
      step: 2,
      generation: 2,
      sampleRate: 16000,
      channels: 1,
      frames: 24000, // 1.5 s
      pcm: makeQuietSinePcm(24000, 1, 16000, 660),
    };

    await installAudioContextCounter(page);
    const harness = await mockAudioApp(page, {
      instrumentId: 'whisper_speech',
      panelId: 'speech',
      script: SPEECH_STAGE_SCRIPT,
      sessionAudio: true,
      clips: [clip1, clip2],
      initialSteps: [1],
    });

    await page.setViewportSize({ width: 960, height: 640 });
    await page.goto(`${ORIGIN}/v0/blueprint?token=${TOKEN}&instrument=whisper_speech&audio=1`);

    // 1. Verify /v0/audio?source=speech_audio&step=1 fetch with Bearer auth and clip metadata in Luau.
    const initial = await waitUiStats(
      page,
      'speech',
      (s) =>
        s.state === 'ready' &&
        !s.errorCard &&
        s.frames >= 2 &&
        Number(s.stateValues.audio_duration) === 3 &&
        Number(s.stateValues.audio_rate) === 16000 &&
        Number(s.stateValues.audio_channels) === 1 &&
        s.widgets.some((w) => w.kind === 'button' && w.label === 'Play'),
      consoleLines,
    );

    expect(initial.stateValues.audio_playing).toBe(false);
    expect(initial.stateValues.audio_pos).toBe(0);
    expect(initial.stateValues.cursor_live).toBe(true);
    expect(initial.stateValues.cursor_step).toBe(1);
    expect(initial.canvasPrimitivesDrawn ?? 0).toBeGreaterThan(0);

    await expect.poll(() => harness.audioRequests.length, { timeout: 10_000 }).toBeGreaterThanOrEqual(1);
    expect(harness.audioRequests[0].source).toBe('speech_audio');
    expect(harness.audioRequests[0].step).toBe('1');
    expect(harness.audioRequests[0].authorization).toBe(`Bearer ${TOKEN}`);
    expect(await audioContextCount(page)).toBe(1);

    // 2. Click Play with a real pointer click: audio.playing() == true, live cursor pins, playhead advances monotonically.
    await pacedButtonClick(page, 'speech', 'Play', consoleLines);

    const playing1 = await waitUiStats(
      page,
      'speech',
      (s) =>
        s.stateValues.audio_playing === true &&
        s.stateValues.cursor_live === false &&
        Number(s.stateValues.audio_pos) > 0.02,
      consoleLines,
    );
    const pos1 = Number(playing1.stateValues.audio_pos);
    expect(pos1).toBeGreaterThan(0.02);

    // Step 2 arrives on the host while step 1 plays: history updates to [1, 2]
    // while the pinned cursor stays on step 1 without interrupting playback.
    harness.setAvailableSteps([1, 2]);
    await page.evaluate(() => (window as unknown as { caliperBlueprint: { refresh(): Promise<void> } }).caliperBlueprint.refresh());
    const playing2 = await waitUiStats(
      page,
      'speech',
      (s) =>
        s.stateValues.audio_playing === true &&
        Number(s.stateValues.audio_pos) > pos1 + 0.03 &&
        Boolean(s.cursorState?.steps?.includes(2)),
      consoleLines,
    );
    const pos2 = Number(playing2.stateValues.audio_pos);
    expect(pos2).toBeGreaterThan(pos1);
    expect(playing2.stateValues.cursor_live).toBe(false);
    expect(playing2.stateValues.cursor_step).toBe(1);

    // 3. Pause holds playhead steady, then intra-clip canvas.drag seek jumps audio.position() to target timestamp.
    await pacedButtonClick(page, 'speech', 'Pause', consoleLines);
    const paused = await waitUiStats(
      page,
      'speech',
      (s) => s.stateValues.audio_playing === false && s.widgets.some((w) => w.kind === 'button' && w.label === 'Play'),
      consoleLines,
    );
    const pausedPos = Number(paused.stateValues.audio_pos);
    expect(pausedPos).toBeGreaterThan(0.02);
    // A held draw exposes only Stop. Read the timeline from a complete frame.
    const steady = await waitUiStats(page, 'speech',
      (s) => s.state === 'ready' && s.frames >= paused.frames + 3, consoleLines);
    expect(steady.stateValues.audio_playing).toBe(false);
    expect(Math.abs(Number(steady.stateValues.audio_pos) - pausedPos)).toBeLessThan(1e-4);

    // Drag the time_cursor handle to 60% of the 3.0 s clip (~1.80 s).
    const tl = steady.widgets.find((w) => w.kind === 'canvas' && w.label === 'speech_timeline');
    expect(tl, 'speech_timeline canvas widget reported').toBeDefined();
    const box = await canvasOrigin(page, 'speech');
    const trackX0 = 24;
    const trackW = Math.max(100, tl!.rect[2] - 48);
    const trackY = 148;
    const startFrac = Math.min(1, Math.max(0, pausedPos / 3.0));
    const targetFrac = 0.6;
    const startX = box.left + tl!.rect[0] + trackX0 + startFrac * trackW;
    const targetX = box.left + tl!.rect[0] + trackX0 + targetFrac * trackW;
    const dragY = box.top + tl!.rect[1] + trackY;

    await page.mouse.move(startX, dragY);
    const f0 = await waitUiStats(page, 'speech', (s) => s.frames > steady.frames, consoleLines);
    await page.mouse.down();
    const f1 = await waitUiStats(page, 'speech', (s) => s.frames > f0.frames, consoleLines);
    await page.mouse.move(targetX, dragY, { steps: 6 });
    const f2 = await waitUiStats(page, 'speech', (s) => s.frames > f1.frames + 1, consoleLines);
    await page.mouse.up();
    const afterDrag = await waitUiStats(
      page,
      'speech',
      (s) => s.frames > f2.frames && Math.abs(Number(s.stateValues.audio_pos) - 1.8) < 0.25,
      consoleLines,
    );
    expect(Math.abs(Number(afterDrag.stateValues.audio_pos) - 1.8)).toBeLessThan(0.25);

    // Resume playback from scrubbed timestamp, then switch outer step cursor to Step 2.
    await pacedButtonClick(page, 'speech', 'Play', consoleLines);
    await waitUiStats(
      page,
      'speech',
      (s) => s.stateValues.audio_playing === true && Number(s.stateValues.audio_pos) > 1.55,
      consoleLines,
    );

    // 4. Step cursor change (step 1 -> step 2) fetches /v0/audio?step=2, pauses playback, and resets playhead to 0.0.
    await pacedButtonClick(page, 'speech', 'Step 2', consoleLines);
    const atStep2 = await waitUiStats(
      page,
      'speech',
      (s) =>
        s.stateValues.cursor_step === 2 &&
        s.stateValues.audio_playing === false &&
        Number(s.stateValues.audio_pos) === 0 &&
        Math.abs(Number(s.stateValues.audio_duration) - 1.5) < 1e-3,
      consoleLines,
    );
    expect(atStep2.stateValues.audio_playing).toBe(false);
    expect(atStep2.stateValues.audio_pos).toBe(0);
    expect(Number(atStep2.stateValues.audio_duration)).toBeCloseTo(1.5, 3);

    const step2Fetch = harness.audioRequests.find((r) => r.source === 'speech_audio' && r.step === '2');
    expect(step2Fetch, 'GET /v0/audio?source=speech_audio&step=2 issued').toBeDefined();
    expect(step2Fetch!.authorization).toBe(`Bearer ${TOKEN}`);
    expect(pageErrors).toEqual([]);
  });
});
