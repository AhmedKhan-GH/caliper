// Browser UI pieces through the production session page. Native pixel parity runs in session_ui_parity.spec.ts.

import { test, expect, type Page } from '@playwright/test';
import fs from 'node:fs';
import path from 'node:path';
import { PIECE_UI_TYPE_ERROR, PROGRAM_UI_ERROR, PROGRAM_UI_OVER_MEMORY } from '../src/codes.gen.js';
import {
  f32, f64, mockApp, openBlueprint, pageState, panelData, PAGE_CANVAS, snapshot, tensorSlot,
  VIEWS_FILES, WASM, type Json, type MockApp, type Rect,
} from './blueprint-mock.js';
import { attachUiPiece, bindUiFixtureSlots, stateDeclarations } from './ui-snapshot.js';
import { appSideMissing, decodePng, REPO } from './util.js';

const WAIT_MS = 90_000;

interface UiStats {
  state: string;
  code: string;
  message: string;
  line: number;
  frames: number;
  memoryBytes: number;
  widgetsDrawn: number;
  sourcesBound: number;
  sourcesReady: number;
  plotPointsDrawn: number;
  canvasPrimitivesDrawn: number;
  commandsQueued?: number;
  frameMs?: number;
  slowFrame?: boolean;
  errorCard: boolean;
  partialFrame?: boolean;
  heldMark?: boolean;
  states: Record<string, unknown>;
  keptLastGoodFrame: boolean;
  shownStep: number | null;
  widgets: { kind: string; label: string; rect: [number, number, number, number] }[];
}

const STANDALONE_HEALTHY_SCRIPT = `--!strict

local overlay_mode: number = 2

local function draw(ctx: UiContext): ()
    local raw_gain: any = state.get("gain")
    local gain: number = if type(raw_gain) == "number" then raw_gain else 1.5
    local raw_show: any = state.get("show_baseline")
    local show_baseline: boolean = if type(raw_show) == "boolean" then raw_show else true
    local raw_clicks: any = state.get("boost_clicks")
    local clicks: number = if type(raw_clicks) == "number" then raw_clicks else 0

    ui.text("Standalone UI Piece")
    ui.text_muted(string.format("%.0f x %.0f px", ctx.width, ctx.height))

    local next_gain, gain_changed = ui.slider("Gain", gain, 0.1, 4.0)
    if gain_changed then
        gain = next_gain
        state.set("gain", gain)
    end

    ui.row(function(): ()
        local next_show, show_changed = ui.checkbox("Show baseline", show_baseline)
        if show_changed then
            show_baseline = next_show
            state.set("show_baseline", show_baseline)
        end

        if ui.button("Boost +0.5") then
            gain = math.min(4.0, gain + 0.5)
            clicks = clicks + 1
            state.set("gain", gain)
            state.set("boost_clicks", clicks)
        end
    end)

    local next_mode, mode_changed = ui.segmented("Overlay", overlay_mode, { "Line", "Band" })
    if mode_changed then
        overlay_mode = next_mode
    end

    ui.progress_bar(gain / 4.0, string.format("Gain %.0f%%", (gain / 4.0) * 100.0))

    local s = sources.series("raw")
    local xs: { number } = {}
    local ys: { number } = {}
    if s ~= nil then
        xs = s.x
        for i = 1, #s.y do
            table.insert(ys, s.y[i] * gain)
        end
    end

    ui.text_mono(string.format("gain=%.2f  boosts=%d", gain, clicks))

    local strip = canvas.reserve("viridis_strip", 256, 20)
    local sx0 = math.floor(strip.x)
    local sy0 = math.floor(strip.y)
    for i = 0, 15 do
        canvas.rect_filled(sx0 + i * 16, sy0, 16, 20, theme.colormap("viridis", i / 15))
    end
    canvas.rect(sx0, sy0, 256, 20, theme.rule, 1.0)

    if plot.begin("Signal", { height = 220, x_label = "step", y_label = "value" }) then
        plot.hline("zero", 0.0, { color = theme.rule })
        if overlay_mode == 2 and #xs > 0 then
            plot.shaded("envelope", xs, ys, 0.0, { fill_color = theme.accent, fill_alpha = 0.18 })
        end
        plot.line("scaled", xs, ys, { color = theme.accent, line_weight = 2.0 })
        plot.finish()
    end
end

return {
    draw = draw,
}
`;


type States = Record<string, boolean | number | string>;

interface PieceFixture {
  source: string;
  tensors?: Record<string, Json>;
  series?: Record<string, { x: Json; y: Json }>;
  tables?: Record<string, Json>;
  boundSources?: Json[];
  generation?: number;
}

interface InstrumentFixture {
  id: string;
  blueprint: Json;
  panels: Record<string, PieceFixture>;
  states: States;
  cursor?: Json;
  keptSteps?: number[];
  resources?: Json[];
  runState?: Json | null;
  blueprintVersion?: number;
  frameVersion?: number;
}

function uiFixture(id: string, panel: string, title: string, source: string, states: States,
                   series?: PieceFixture['series']): InstrumentFixture {
  const blueprint = { caliper_blueprint: 4, instrument: { title }, layout: panel,
    panel: [{ id: panel, primitive: 'ui', title }] };
  return { id, blueprint, panels: { [panel]: { source, series } }, states };
}

function signalFixture(id: string): InstrumentFixture {
  const steps = Array.from({ length: 64 }, (_, i) => i);
  const raw = { x: f64(steps), y: f64(steps.map((i) => Math.sin(i * 0.25) + 0.3 * Math.cos(i * 0.7))) };
  return uiFixture(id, 'explorer', 'Signal Explorer', STANDALONE_HEALTHY_SCRIPT,
    { gain: 1.5, show_baseline: true, boost_clicks: 0 }, { raw });
}

function fixtureTensor(value: Json): Json {
  if (typeof value.base64 === 'string') {
    return { dtype: value.dtype, shape: value.shape, base64: value.base64 };
  }
  if (value.dtype === 'f32') return f32(value.values, value.shape);
  if (value.dtype === 'f64') return f64(value.values, value.shape);
  throw new Error(`No encoded tensor for ${value.dtype}`);
}

function fixtureSources(piece: PieceFixture): Map<string, Json> {
  const slots = [...Object.keys(piece.tensors ?? {}), ...Object.keys(piece.series ?? {}), ...Object.keys(piece.tables ?? {})];
  const sources = new Map<string, Json>(slots.map((slot) => [slot, { slot, source: slot, state: 'ready', on_demand: false }]));
  for (const bound of piece.boundSources ?? []) sources.set(bound.slot, { on_demand: false, ...bound });
  return sources;
}

function fixturePanel(id: string, piece: PieceFixture): Json {
  const slots: Json[] = [];
  const sources = fixtureSources(piece);
  for (const [name, tensor] of Object.entries(piece.tensors ?? {})) {
    const bound = sources.get(name);
    slots.push(tensorSlot(name, bound?.source ?? name, fixtureTensor(tensor), {
      steps: tensor.steps,
      step: bound?.step,
      generation: tensor.generation ?? 1,
      truncated: tensor.truncated ?? false,
    }));
  }
  for (const [name, series] of Object.entries(piece.series ?? {})) {
    slots.push(tensorSlot(name, name, series.y, { steps: series.x }));
  }
  for (const [name, table] of Object.entries(piece.tables ?? {})) {
    slots.push({ slot: name, binding: name, source: name, column: '', index: 0, kind: 'table',
      generation: 1, truncated: false, live_only: false, columns: table.columns, values: table.rows });
  }
  return panelData(id, 'ui', slots, { generation: piece.generation ?? 1, sources: [...sources.values()] });
}

function uiApp(...fixtures: InstrumentFixture[]): MockApp {
  const app: MockApp = { snapshots: {}, requests: [] };
  for (const fixture of fixtures) {
    app.snapshots[fixture.id] = (args: Json) => {
      const blueprintVersion = `b${fixture.blueprintVersion ?? 1}`;
      const panelRevisions = Object.values(fixture.panels).map((panel) => panel.generation ?? 1);
      const mode = args.cursor_step === undefined ? 'follow' : String(args.cursor_step);
      const frameVersion = [blueprintVersion, fixture.frameVersion ?? 1, mode, ...panelRevisions].join(':');
      const answer = snapshot(fixture.id, fixture.blueprint, { blueprint_version: blueprintVersion, frame_version: frameVersion,
        blueprint: undefined, frame: undefined });
      if (args.known_blueprint !== blueprintVersion) {
        const blueprint = structuredClone(fixture.blueprint);
        blueprint.state = stateDeclarations(fixture.states);
        for (const [panel, piece] of Object.entries(fixture.panels)) {
          bindUiFixtureSlots(blueprint, panel, [...fixtureSources(piece).keys()]);
          attachUiPiece(blueprint, panel, piece.source, { frameMs: 16 });
        }
        answer.result.blueprint = { text: JSON.stringify(blueprint), pieces: [] };
      }
      if (args.known_frame !== frameVersion) {
        const { result } = snapshot(fixture.id, fixture.blueprint, { frame: {
          panels: Object.entries(fixture.panels).map(([panel, piece]) => fixturePanel(panel, piece)),
          states: fixture.states,
          ...(fixture.cursor ? { cursor: fixture.cursor } : {}),
          kept_steps: fixture.keptSteps?.map((step) => [step, 0, 1]) ?? [],
          resources: fixture.resources ?? [],
          run_state: fixture.runState ?? null,
          page_step: args.cursor_step,
        } });
        answer.result.frame = result.frame;
      }
      return answer;
    };
  }
  return app;
}

function assertReadOnly(app: MockApp): void {
  const commands = app.requests.filter(({ name }) => !name.startsWith('GET ')).map(({ name }) => name);
  expect(commands).toContain('page.snapshot');
  expect(commands.filter((name) => name !== 'page.snapshot' && name !== 'instrument.list')).toEqual([]);
}

async function canvasOrigin(page: Page) {
  const box = await page.locator(PAGE_CANVAS).boundingBox();
  if (!box) throw new Error('Missing session canvas');
  return { left: box.x, top: box.y, right: box.x + box.width, bottom: box.y + box.height };
}

async function clipPanel(page: Page, panel: string) {
  const { left, top } = await canvasOrigin(page);
  const { page: facts } = await pageState(page);
  const rect: Rect = facts.panels[panel].contentRect;
  return { x: Math.ceil(left + rect.x), y: Math.ceil(top + rect.y), width: Math.floor(rect.w) - 1, height: Math.floor(rect.h) - 1 };
}

async function waitUiStats(
  page: Page,
  panelId: string,
  opts: {
    minFrames: number;
    expectState?: string;
    expectErrorCard?: boolean;
    expectCodes?: string[];
    expectClicks?: number;
    expectStates?: Record<string, unknown>;
  },
  consoleLines: string[],
): Promise<UiStats> {
  // A held panel can have completed frames but expose only the Stop button.
  const expectState = opts.expectState ?? (opts.expectErrorCard === false ? 'ready' : undefined);
  try {
    const match = await page.waitForFunction(
      ([panelId, opts]) => {
        const facts = (window as any).caliperBlueprint?.debugState().page;
        const ui: UiStats | undefined = facts?.uiPieces?.[panelId as string];
        if (!ui) return false;
        const o = opts as {
          minFrames: number;
          expectState?: string;
          expectErrorCard?: boolean;
          expectCodes?: string[];
          expectClicks?: number;
          expectStates?: Record<string, unknown>;
        };
        if (Number(ui.frames ?? 0) < o.minFrames) return false;
        if (o.expectState !== undefined && ui.state !== o.expectState) return false;
        if (o.expectErrorCard !== undefined && Boolean(ui.errorCard) !== o.expectErrorCard) return false;
        if (o.expectCodes !== undefined && !o.expectCodes.includes(ui.code)) return false;
        if (o.expectClicks !== undefined && Number(facts.states?.boost_clicks) !== o.expectClicks) return false;
        if (o.expectStates !== undefined) {
          for (const [k, v] of Object.entries(o.expectStates)) {
            if (facts.states?.[k] !== v) return false;
          }
        }
        return { ...ui, states: facts.states };
      },
      [panelId, { ...opts, expectState }] as const,
      // The next animation frame can already show Held for a new draw.
      { timeout: WAIT_MS, polling: expectState === 'ready' ? 'raf' : 100 },
    );
    try {
      return await match.jsonValue() as UiStats;
    } finally {
      await match.dispose();
    }
  } catch (e) {
    const diag = await page.evaluate(() => (window as any).caliperBlueprint?.debugState?.() ?? null).catch(() => null);
    throw new Error(`${e}; state=${JSON.stringify(diag)?.slice(0, 3000)}; console=${consoleLines.slice(-20).join(' | ')}`);
  }
}

async function pacedClick(
  page: Page,
  panelId: string,
  x: number,
  y: number,
  consoleLines: string[],
  opts?: { shift?: boolean },
): Promise<UiStats> {
  const cur = await waitUiStats(page, panelId, { minFrames: 1, expectErrorCard: false }, consoleLines);
  await page.mouse.move(x, y);
  const hovered = await waitUiStats(page, panelId, { minFrames: cur.frames + 1, expectErrorCard: false }, consoleLines);
  if (opts?.shift) await page.keyboard.down('Shift');
  await page.mouse.down();
  const pressed = await waitUiStats(page, panelId, { minFrames: hovered.frames + 1, expectErrorCard: false }, consoleLines);
  await page.mouse.up();
  const released = await waitUiStats(page, panelId, { minFrames: pressed.frames + 1, expectErrorCard: false }, consoleLines);
  if (opts?.shift) {
    await page.keyboard.up('Shift');
    return waitUiStats(page, panelId, { minFrames: released.frames + 1, expectErrorCard: false }, consoleLines);
  }
  return released;
}

test.describe('Session UI Pieces', () => {
  // The probe panels draw the data their sources already hold. These browser fixtures send no evaluation commands.
  const probePages = (): Json => {
    const tensors: Json = {
      labels: { shape: [512], dtype: 'f32', values: Array.from({ length: 512 }, (_, i) => i % 10), truncated: false },
    };
    for (let p = 0; p < 8; p++) {
      tensors[`images_${p}`] = {
        shape: [64, 784], dtype: 'f32', truncated: false,
        values: Array.from({ length: 64 * 784 }, (_, i) => (i % 28) / 27),
      };
    }
    return tensors;
  };
  const partialReply = (rows: number): Json => ({
    shape: [rows, 12], dtype: 'f32', generation: 1, truncated: false,
    values: Array.from({ length: rows }, () => [1, 99, ...Array(10).fill(Math.log(0.1))]).flat(),
  });
  const probeCases = [
    {
      name: 'digit_occlusion', panel: 'probe_stage', piece: 'mnist_transform_probe/8',
      states: { probe_method: 'occlusion', probe_digit: 511 } as Record<string, unknown>,
      extra: {} as Json,
      expectStates: { probe_count: 512, probe_digit: 511 } as Record<string, unknown>, widget: 'Probe Digit', primitives: true,
    },
    {
      name: 'spatial_robustness', panel: 'landscape', piece: 'spatial_robustness/2',
      states: { probe_digit: 511 } as Record<string, unknown>,
      extra: {
        eval_reply: partialReply(1 + 6 * 13 * 31),
        draws: { shape: [512, 50], dtype: 'f32', values: Array.from({ length: 512 * 50 }, () => 0), truncated: false },
      } as Json,
      expectStates: { probe_digit: 511, sr_land_done: 0 } as Record<string, unknown>, widget: 'Test Digit', primitives: true,
    },
    {
      name: 'spatial_robustness', panel: 'probe_scores', piece: 'mnist_probe_scores/4',
      states: { probe_digit: 511, sr_digit: 511, sr_true: 1, sr_wrong: 0,
        ...Object.fromEntries(Array.from({ length: 10 }, (_, c) => [`sr_score_${c}`, c === 1 ? 0.91 : 0.01])),
      } as Record<string, unknown>,
      extra: {
        eval_reply: partialReply(256 * 9),
      } as Json,
      expectStates: { probe_digit: 511, sr_digit: 511, sr_scan_digits: 0 } as Record<string, unknown>, widget: '', primitives: true,
    },
    {
      name: 'spatial_robustness', panel: 'robustness_chart', piece: 'robustness_chart/1',
      states: { sr_acc_natural: -1, sr_acc_random: -1, sr_acc_worst: -1, sr_acc_grid: -1, sr_acc_step: -1 } as Record<string, unknown>,
      extra: {} as Json,
      // The chart draws a plot of the served series, with the step cursor.
      series: true,
      expectStates: {} as Record<string, unknown>, widget: '', primitives: false,
    },
  ];
  for (const c of probeCases) {
    const name = c.name;
    test(`${name} ${c.panel} displays from its served sources without write commands`, async ({ page }, info) => {
      test.skip(info.project.name === 'canvas2d', 'UI pieces draw with WebGPU');
      test.setTimeout(120_000);
      const source = fs.readFileSync(path.join(REPO, `examples/mnist/pieces/${c.piece}/ui.luau`), 'utf8');
      const fixtureDir = process.env.CALIPER_EXEMPLAR_LIVE_DIR;
      const expected = Object.fromEntries(Object.entries(c.expectStates).map(([id]) => [id, -1]));
      const fixture = uiFixture(name, c.panel, name, source, { ...expected, ...c.states } as States);
      const piece = fixture.panels[c.panel];
      if (fixtureDir && name === 'digit_occlusion') {
        const recording = JSON.parse(fs.readFileSync(path.join(fixtureDir, `fix-pr9-${name}-web.json`), 'utf8'));
        const input = recording.data[name][c.panel].data;
        piece.tensors = Object.fromEntries(Object.entries(input.tensors as Record<string, Json>).map(([id, tensor]) => [id,
          typeof tensor.values?.base64 === 'string' ? { ...tensor, ...tensor.values, dtype: tensor.values.dtype } : tensor,
        ]));
        piece.series = input.series;
        piece.boundSources = input.bound_sources;
        for (const [id, value] of Object.entries(input.states))
          if (typeof value === 'number' || typeof value === 'string' || typeof value === 'boolean') fixture.states[id] = value;
      } else {
        piece.tensors = { ...probePages(), ...c.extra };
        if (name === 'digit_occlusion') {
          piece.series = { loss: { x: f64([99]), y: f64([0.12]) } };
        } else if (c.series) {
          const steps = Array.from({ length: 64 }, (_, i) => 2 * (i + 1));
          const line = (level: number) => ({ x: f64(steps), y: f64(steps.map((_, i) => level + 0.001 * i)) });
          piece.series = {
            natural: line(0.9), random: line(0.8), worst: line(0.5),
          };
        }
      }
      const optionalReply = c.panel === 'probe_stage' ? 'eval_result' : c.panel === 'probe_scores' ? 'grid_reply' : null;
      if (optionalReply && !piece.boundSources?.some((bound) => bound.slot === optionalReply)) {
        (piece.boundSources ??= []).push({ source: optionalReply, slot: optionalReply, state: 'unavailable', on_demand: true });
      }
      const mock = uiApp(fixture);
      const errors: string[] = [];
      page.on('pageerror', (e) => errors.push(e.message));
      await mockApp(page, mock, WASM);
      await page.setViewportSize({ width: 1440, height: 900 });
      await openBlueprint(page, name);
      const stats = await waitUiStats(page, c.panel, {
        minFrames: 3, expectState: 'ready', expectErrorCard: false, expectStates: c.expectStates,
      }, errors);
      expect(stats.state).toBe('ready');
      if (c.widget) expect(stats.widgets.some((w) => w.label === c.widget)).toBe(true);
      if (c.primitives) expect(stats.canvasPrimitivesDrawn).toBeGreaterThan(0);
      if (c.series) expect(stats.plotPointsDrawn).toBeGreaterThan(0);
      expect(stats.commandsQueued).toBe(0);
      assertReadOnly(mock);
      expect(errors).toEqual([]);
    });
  }

  test('source gate accepts mixed cadences and a cold evaluation binding', async ({ page }, info) => {
    test.skip(info.project.name === 'canvas2d', 'UI pieces draw with WebGPU');
    test.setTimeout(120_000);
    const script = `--!strict
return { draw = function(ctx: UiContext): ()
    local evaluation = sources.tensor("probs")
    ui.text(if evaluation then "Evaluated" else "Awaiting evaluation")
    state.set("has_evaluation", evaluation ~= nil)
    state.set("evaluation_value", if evaluation then evaluation.values[1] else -1)
    local left = sources.tensor("left")
    if left then state.set("left_value", left.values[1]) end
    if ui.button("Review step 10") then cursor.set(10) end
    ui.text("Step " .. tostring(ctx.step or 0))
    state.set("drawn_step", ctx.step or 0)
    if ui.button("Resume") then state.set("resume_step", ctx.step or 0) end
    state.set("can_evaluate", ctx.can_evaluate)
    state.set("current_run", ctx.run_state or "")
end }`;
    const fixture = uiFixture('loading_gate', 'pair', 'Source Pair', script, { has_evaluation: false,
      evaluation_value: -1, left_value: -1, drawn_step: -1, resume_step: -1, can_evaluate: true, current_run: '' });
    const mock = uiApp(fixture);
    const panel = fixture.panels.pair;
    const tensors = panel.tensors = { left: { dtype: 'f32', shape: [1], values: [1] } } as Record<string, Json>;
    fixture.cursor = { step: 30, first: 10, latest: 30, live: true, playing: false, speed: 10 };
    fixture.keptSteps = [10, 30];
    const sources: Json[] = panel.boundSources = [
      { source: 'left', slot: 'left', state: 'ready', step: 1 },
      { source: 'right', slot: 'right', state: 'pending', step: null },
      { source: 'eval_probs', slot: 'probs', state: 'unavailable', step: null, on_demand: true },
    ];
    panel.generation = 1;
    await mockApp(page, mock, WASM);
    await openBlueprint(page, 'loading_gate');
    const waitGate = async (state: string, ready: number, shown: number | null, leftValue?: number) => {
      const match = await page.waitForFunction(([state, ready, shown, leftValue]) => {
        const facts = (window as any).caliperBlueprint?.debugState().page;
        const s = facts?.uiPieces?.pair;
        return s?.state === state && s.sourcesReady === ready && s.shownStep === shown &&
          (leftValue === undefined || facts.states.left_value === leftValue) ? { ...s, states: facts.states } : null;
      }, [state, ready, shown, leftValue], { timeout: WAIT_MS });
      try {
        return await match.jsonValue();
      } finally {
        await match.dispose();
      }
    };
    const loading = await waitGate('loading', 2, null);
    expect(loading.sourcesBound).toBe(3);
    expect(loading.states.drawn_step).toBe(-1);
    expect(loading.widgetsDrawn).toBe(0);
    expect(loading.partialFrame).toBe(false);
    sources[1] = { source: 'right', slot: 'right', state: 'ready', step: 1 };
    ++panel.generation;
    const first = await waitGate('ready', 3, 1);
    expect(first.states.drawn_step).toBe(1);
    sources[0].step = 2;
    sources[1] = { source: 'right', slot: 'right', state: 'pending', step: null };
    ++panel.generation;
    const held = await waitGate('loading', 2, 1);
    expect(held.keptLastGoodFrame).toBe(true);
    // A newer live step that is still arriving is the normal flow: its frame carries no held mark.
    expect(held.heldMark).toBe(false);
    expect(held.states.drawn_step).toBe(1);
    expect(held.partialFrame).toBe(false);
    const resume = held.widgets.find((w: any) => w.kind === 'button' && w.label === 'Resume');
    expect(resume).toBeDefined();
    const box = await canvasOrigin(page);
    await page.mouse.click(box.left + resume.rect[0] + resume.rect[2] / 2,
      box.top + resume.rect[1] + resume.rect[3] / 2, { delay: 40 });
    await page.waitForFunction(() =>
      (window as any).caliperBlueprint.debugState().page.states.resume_step === 1);
    sources[1] = { source: 'right', slot: 'right', state: 'ready', step: 1 };
    ++panel.generation;
    const swapped = await waitGate('ready', 3, 2);
    expect(swapped.states.drawn_step).toBe(2);
    expect(swapped.partialFrame).toBe(false);
    sources[1].step = 2;
    ++panel.generation;
    const aligned = await waitGate('ready', 3, 2);
    expect(aligned.states.drawn_step).toBe(2);
    sources[1].state = 'unavailable';
    ++panel.generation;
    const empty = await waitGate('empty', 2, 2);
    expect(empty.keptLastGoodFrame).toBe(false);
    expect(empty.partialFrame).toBe(false);

    // Scrub using the piece while the server still has the latest payload in flight.
    sources[0].step = 30;
    sources[1] = { source: 'right', slot: 'right', state: 'ready', step: 1 };
    // The server gives an evaluation source without a stated history no step, live or held: the reply
    // has no time axis (its data holds the model step).
    sources[2] = { source: 'eval_probs', slot: 'probs', state: 'ready', step: null, on_demand: true };
    tensors.left.values = [30];
    tensors.probs = { dtype: 'f32', shape: [1], values: [1] };
    ++panel.generation;
    const latest = await waitGate('ready', 3, 30);
    expect(latest.states.left_value).toBe(30);
    const scrub = latest.widgets.find((w: any) => w.label === 'Review step 10');
    await page.mouse.click(box.left + scrub.rect[0] + scrub.rect[2] / 2,
      box.top + scrub.rect[1] + scrub.rect[3] / 2, { delay: 40 });
    const scrubbed = await waitGate('loading', 2, 30);
    expect(scrubbed.keptLastGoodFrame).toBe(true);
    // While the scrub is in flight, the kept frame still holds the reply.
    expect(scrubbed.states.evaluation_value).toBe(1);
    // The kept step 30 frame is marked from the first held frame because the cursor asks for step 10.
    expect(scrubbed.heldMark).toBe(true);
    await expect.poll(() => mock.requests.some((r) => r.name === 'page.snapshot' && r.args.cursor_step === 10)).toBe(true);

    // An evaluation answers the present model, so at the held cursor of step 10 the piece still reads
    // the newest reply, 1, as in the app. The server sends that reply with no step, so this case is a
    // guard: the controller's exemption for on-demand sources matters for a source with a stated
    // history, which the next test checks.
    const evaluationAtHeldCursor = 1;
    sources[0].step = 10;
    tensors.left.values = [10];
    ++panel.generation;
    const retained = await waitGate('ready', 3, 10);
    expect(retained.states.left_value).toBe(10);
    expect(retained.states.evaluation_value).toBe(evaluationAtHeldCursor);
    expect(retained.states.has_evaluation).toBe(true);
    expect(retained.heldMark).toBe(false);

    sources[0] = { source: 'left', slot: 'left', state: 'ready', step: 30, no_history: true };
    sources[1].step = 10;
    sources[2].no_history = true;
    tensors.left.values = [30];
    ++panel.generation;
    const newestOnly = await waitGate('ready', 3, 10, 30);
    expect(newestOnly.states.left_value).toBe(30);
    expect(newestOnly.states.evaluation_value).toBe(evaluationAtHeldCursor);
    expect(newestOnly.heldMark).toBe(false);

    // The viewer receives the run state and the served evaluation reply in both attached and detached states.
    for (const word of ['none', 'running', 'pausing', 'paused', 'stepping', 'finished', '']) {
      fixture.runState = word ? { state: word, attached: true, script: 'fixture', control: true, why_not: '', params: [], actions: [] } : null;
      ++panel.generation;
      await waitUiStats(page, 'pair', { minFrames: 1, expectState: 'ready', expectStates: {
        current_run: word, can_evaluate: false, evaluation_value: evaluationAtHeldCursor,
      } }, []);
    }
    assertReadOnly(mock);
  });

  test('a recorded evaluation keeps its reply while a scrub is in flight', async ({ page }, info) => {
    test.skip(info.project.name === 'canvas2d', 'UI pieces draw with WebGPU');
    test.setTimeout(120_000);
    const script = `--!strict
return { draw = function(ctx: UiContext): ()
    local recorded = sources.tensor("recorded")
    local newest = sources.tensor("newest")
    state.set("recorded_value", if recorded then recorded.values[1] else -1)
    state.set("newest_value", if newest then newest.values[1] else -1)
    state.set("drawn_step", ctx.step or 0)
    if ui.button("Review step 10") then cursor.set(10) end
end }`;
    const fixture = uiFixture('recorded_eval', 'pair', 'Recorded Evaluation', script,
      { recorded_value: -1, newest_value: -1, drawn_step: -1 });
    const mock = uiApp(fixture);
    const panel = fixture.panels.pair;
    fixture.cursor = { step: 30, first: 10, latest: 30, live: true, playing: false, speed: 10 };
    fixture.keptSteps = [10, 30];
    // As the server sends them at a live cursor: the evaluation source with a stated history carries the
    // step of its reply, and the one without a stated history carries no step.
    const sources = panel.boundSources = [
      { source: 'eval_recorded', slot: 'recorded', state: 'ready', step: 30, on_demand: true },
      { source: 'eval_reply', slot: 'newest', state: 'ready', step: null, on_demand: true },
    ];
    const tensors = panel.tensors = {
      recorded: { dtype: 'f32', shape: [1], values: [30] },
      newest: { dtype: 'f32', shape: [1], values: [1] },
    };
    await mockApp(page, mock, WASM);
    await openBlueprint(page, 'recorded_eval');
    const live = await waitUiStats(page, 'pair', {
      minFrames: 1, expectState: 'ready', expectStates: { recorded_value: 30 },
    }, []);
    expect(live.states.newest_value).toBe(1);
    const box = await canvasOrigin(page);
    const review = live.widgets.find((w) => w.label === 'Review step 10');
    expect(review).toBeDefined();
    const [x, y, width, height] = review!.rect;
    await page.mouse.click(box.left + x + width / 2, box.top + y + height / 2, { delay: 40 });
    // The scrub is in flight: the piece draws at step 10 before the held payload comes. It keeps the
    // recorded reply of step 30 and the newest reply, and it never reads nil, which would make it ask
    // again. The held payload then brings the recorded reply of step 10.
    const inFlight = await waitUiStats(page, 'pair', {
      minFrames: 1, expectStates: { drawn_step: 10 },
    }, []);
    expect(inFlight.states.recorded_value).toBe(30);
    expect(inFlight.states.newest_value).toBe(1);
    sources[0].step = 10;
    tensors.recorded.values = [10];
    panel.generation = 2;
    const retained = await waitUiStats(page, 'pair', {
      minFrames: 1, expectStates: { recorded_value: 10 },
    }, []);
    expect(retained.states.newest_value).toBe(1);
    assertReadOnly(mock);
  });

  test('canvas2d fallback renders WebGPU unavailable notice without errors or WASM fetches', async ({ page }, info) => {
    test.skip(info.project.name !== 'canvas2d', 'Canvas 2D fallback test runs only on canvas2d');
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });

    const mock = uiApp(signalFixture('ui_canvas2d'));
    await mockApp(page, mock, WASM);
    await page.setViewportSize({ width: 800, height: 600 });
    await openBlueprint(page, 'ui_canvas2d');

    await page.waitForFunction(() => {
      const s = (window as any).caliperBlueprint?.debugState();
      return s?.state === 'WebGPU unavailable';
    }, null, { timeout: 15_000 });
    expect((await pageState(page)).state).toBe('WebGPU unavailable');
    expect(mock.requests.some((r) => r.name.startsWith('GET caliper-views'))).toBe(false);
    expect(errors).toEqual([]);
  });

  test('healthy UI piece draws and handles clicks locally without write commands', async ({ page }, info) => {
    test.skip(info.project.name === 'canvas2d', 'UI pieces draw with WebGPU');
    if (!VIEWS_FILES.every((f) => fs.existsSync(path.join(WASM, f)))) {
      appSideMissing(info, `needs the WebAssembly views in ${WASM}`);
    }
    test.setTimeout(120_000);

    const pageErrors: string[] = [];
    const consoleLines: string[] = [];
    page.on('pageerror', (e) => pageErrors.push(e.message));
    page.on('console', (m) => consoleLines.push(`[${m.type()}] ${m.text()}`));

    const mock = uiApp(signalFixture('ui_standalone'));
    await mockApp(page, mock, WASM);
    await page.setViewportSize({ width: 800, height: 600 });
    await openBlueprint(page, 'ui_standalone');

    const before = await waitUiStats(page, 'explorer', { minFrames: 3, expectErrorCard: false }, consoleLines);
    expect(before.state).toBe('ready');
    expect(before.errorCard).toBe(false);
    expect(before.canvasPrimitivesDrawn).toBeGreaterThan(0);
    expect(before.states.gain).toBe(1.5);
    expect(before.states.boost_clicks).toBe(0);

    const btn = before.widgets.find((w) => w.kind === 'button' && w.label === 'Boost +0.5');
    expect(btn, 'Boost +0.5 button widget reported').toBeDefined();

    const box = await canvasOrigin(page);
    const clickX = box.left + btn!.rect[0] + btn!.rect[2] * 0.5;
    const clickY = box.top + btn!.rect[1] + btn!.rect[3] * 0.5;
    await page.mouse.click(clickX, clickY, { delay: 40 });
    await page.mouse.move(1, 1);

    const after = await waitUiStats(page, 'explorer', { minFrames: before.frames + 1, expectErrorCard: false, expectClicks: 1 }, consoleLines);
    expect(after.canvasPrimitivesDrawn).toBeGreaterThan(0);
    expect(after.states.boost_clicks).toBe(1);
    expect(after.states.gain).toBe(2);

    assertReadOnly(mock);
    expect(pageErrors).toEqual([]);
  });

  test.describe('piece text input on a scaled canvas', () => {
    test.use({ deviceScaleFactor: 2 });

    test('focus and local clipboard survive a canvas resize', async ({ page }, info) => {
      test.skip(info.project.name === 'canvas2d', 'UI pieces draw with WebGPU');
      if (!VIEWS_FILES.every((f) => fs.existsSync(path.join(WASM, f)))) {
        appSideMissing(info, `needs the WebAssembly views in ${WASM}`);
      }

      const script = `
return { draw = function(_ctx: UiContext)
    local saved = state.get("filter")
    local filter = if type(saved) == "string" then saved else ""
    local edited, changed = ui.input_text("Filter", filter)
    if changed then state.set("filter", edited) end
end }
`;
      const consoleLines: string[] = [];
      const pageErrors: string[] = [];
      page.on('console', (message) => consoleLines.push(message.text()));
      page.on('pageerror', (error) => pageErrors.push(error.message));

      const panel = 'editor';
      const mock = uiApp(uiFixture('ui_text_resize', panel, 'Text Editor', script, { filter: '' }));
      await mockApp(page, mock, WASM);
      await page.setViewportSize({ width: 800, height: 600 });
      await openBlueprint(page, 'ui_text_resize');
      const before = await waitUiStats(page, panel, { minFrames: 3, expectErrorCard: false }, consoleLines);
      const input = before.widgets.find((widget) => widget.kind === 'input_text' && widget.label === 'Filter');
      expect(input).toBeDefined();

      const canvasSize = () => page.locator(PAGE_CANVAS).evaluate((canvas: HTMLCanvasElement) => {
        const rect = canvas.getBoundingClientRect();
        return { left: rect.left, top: rect.top, width: rect.width, pixels: canvas.width };
      });
      const size = await canvasSize();
      expect(size.pixels).toBeGreaterThan(size.width);
      await page.mouse.click(size.left + input!.rect[0] + input!.rect[2] / 4,
        size.top + input!.rect[1] + input!.rect[3] / 2);
      await page.keyboard.type('ab');
      const typed = await waitUiStats(page, panel, {
        minFrames: before.frames + 1,
        expectErrorCard: false,
        expectStates: { filter: 'ab' },
      }, consoleLines);

      await page.keyboard.press('Control+A');
      await page.keyboard.press('Control+C');
      await page.keyboard.press('End');
      await page.keyboard.press('Control+V');
      const beforeResize = await waitUiStats(page, panel, {
        minFrames: typed.frames + 1,
        expectErrorCard: false,
        expectStates: { filter: 'abab' },
      }, consoleLines);
      await page.keyboard.press('Control+Z');
      const restored = await waitUiStats(page, panel, {
        minFrames: beforeResize.frames + 1,
        expectErrorCard: false,
        expectStates: { filter: 'ab' },
      }, consoleLines);

      await page.setViewportSize({ width: 1024, height: 720 });
      await expect.poll(async () => (await canvasSize()).width).toBeGreaterThan(size.width);
      await page.keyboard.press('End');
      await page.keyboard.press('Control+V');
      const pasted = await waitUiStats(page, panel, {
        minFrames: restored.frames + 1,
        expectErrorCard: false,
        expectStates: { filter: 'abab' },
      }, consoleLines);
      expect(pasted.states.filter).toBe('abab');
      assertReadOnly(mock);
      expect(pageErrors).toEqual([]);
    });
  });

  test('sandbox and static check refusals render Sternbild statusError cards cleanly', async ({ page }, info) => {
    test.skip(info.project.name === 'canvas2d', 'UI pieces draw with WebGPU');
    if (!VIEWS_FILES.every((f) => fs.existsSync(path.join(WASM, f)))) {
      appSideMissing(info, `needs the WebAssembly views in ${WASM}`);
    }
    test.setTimeout(180_000);

    const pageErrors: string[] = [];
    const consoleLines: string[] = [];
    page.on('pageerror', (e) => pageErrors.push(e.message));
    page.on('console', (m) => consoleLines.push(`[${m.type()}] ${m.text()}`));

    const cases: { id: string; codes: string[]; source: string; message?: string }[] = [
      {
        id: 'err_type',
        codes: [PIECE_UI_TYPE_ERROR],
        source: '--!strict\nlocal function draw(_ctx: UiContext): ()\n    local bad: number = "oops"\n    ui.text(tostring(bad))\nend\nreturn { draw = draw }\n',
      },
      {
        id: 'err_image_size',
        // 32,768 x 32,768 pixels reserve 4 GiB of texture before they allocate, which also wraps the 32-bit
        // size_t of wasm32; the reservation refuses the call before any allocation.
        codes: [PROGRAM_UI_OVER_MEMORY],
        message: 'native memory limit',
        source: '--!strict\nlocal function draw(_ctx: UiContext): ()\n    local _i = ui.image("huge", { shape = { 32768, 32768, 4 }, dtype = "f32", values = { 0.5 } })\nend\nreturn { draw = draw }\n',
      },
      {
        id: 'err_draw_memory',
        // Up to 1,500,000 rectangles grow the draw list past the 128 MiB frame host budget, which stops the
        // frame long before the wasm32 heap could see an unchecked allocation failure.
        codes: [PROGRAM_UI_OVER_MEMORY],
        source: '--!strict\nlocal function draw(_ctx: UiContext): ()\n    canvas.begin("flood", 400, 300)\n    for i = 1, 1500000 do\n        canvas.rect_filled(i % 380, (i // 380) % 280, 6, 6, theme.accent)\n    end\n    canvas.finish()\nend\nreturn { draw = draw }\n',
      },
      {
        id: 'err_memory',
        codes: [PROGRAM_UI_OVER_MEMORY],
        source: '--!strict\nlocal function draw(_ctx: UiContext): ()\n    local _big = buffer.create(65 * 1024 * 1024)\nend\nreturn { draw = draw }\n',
      },
    ];

    const mock = uiApp(...cases.map((c) => uiFixture(c.id, 'panel', `Error ${c.id}`, c.source, {})));
    await mockApp(page, mock, WASM);
    await page.setViewportSize({ width: 800, height: 600 });

    for (const c of cases) {
      await openBlueprint(page, c.id);
      const stats = await waitUiStats(page, 'panel', { minFrames: 0, expectErrorCard: true, expectCodes: c.codes }, consoleLines);
      expect(stats.errorCard, `${c.id}: errorCard`).toBe(true);
      expect(c.codes, `${c.id}: error code`).toContain(stats.code);
      if (c.message) expect(stats.message, `${c.id}: error message`).toContain(c.message);

      const clip = await clipPanel(page, 'panel');
      const px = decodePng(await page.screenshot({ clip })).data;
      // Sternbild statusError is #ff664d = (255, 102, 77).
      let errorPixels = 0;
      for (let i = 0; i < px.length; i += 4) {
        if (Math.abs(px[i] - 0xff) <= 4 && Math.abs(px[i + 1] - 0x66) <= 4 && Math.abs(px[i + 2] - 0x4d) <= 4) {
          errorPixels++;
        }
      }
      expect(errorPixels, `${c.id}: expected Sternbild statusError (#ff664d) pixels on error card`).toBeGreaterThan(200);
    }
    expect(pageErrors).toEqual([]);
  });

  test.describe('Sliced Browser UI Pieces', () => {
    const panel = 'slice';
    const instrument = 'sliced_luau';
    // Cross the synchronous VM's 16 million step limit even with one interrupt per iteration.
    const finiteTotal = 16_000_001;
    const finiteAccumulator = `local total = 0
for _i = 1, ${finiteTotal} do
    total += 1
end`;

    test.beforeEach(async ({ page }, info) => {
      test.skip(info.project.name === 'canvas2d', 'UI pieces draw with WebGPU');
      if (!VIEWS_FILES.every((f) => fs.existsSync(path.join(WASM, f)))) {
        appSideMissing(info, `needs the WebAssembly views in ${WASM}`);
      }
      // The Playwright runner enforces this hang guard outside the page.
      test.setTimeout(120_000);
      await page.setViewportSize({ width: 800, height: 600 });
    });

    async function openPiece(page: Page, fixture: InstrumentFixture, beforeSnapshot?: (args: Json) => Promise<void>) {
      const pageErrors: string[] = [];
      const consoleLines: string[] = [];
      page.on('pageerror', (e) => pageErrors.push(e.message));
      page.on('console', (m) => consoleLines.push(`[${m.type()}] ${m.text()}`));
      const mock = uiApp(fixture);
      if (beforeSnapshot) {
        const answer = mock.snapshots[instrument];
        if (typeof answer !== 'function') throw new Error('Missing slice snapshot handler');
        mock.snapshots[instrument] = async (args) => {
          await beforeSnapshot(args);
          return answer(args);
        };
      }
      await mockApp(page, mock, WASM);
      await openBlueprint(page, instrument);
      return { mock, consoleLines, pageErrors };
    }

    async function widgetCenter(page: Page, stats: UiStats, kind: string, label: string) {
      const widget = stats.widgets.find((w) => w.kind === kind && w.label === label);
      expect(widget, `${label} widget reported`).toBeDefined();
      const box = await canvasOrigin(page);
      const [x, y, w, h] = widget!.rect;
      return { x: box.left + x + w / 2, y: box.top + y + h / 2 };
    }

    async function clickControl(page: Page, stats: UiStats, label: string) {
      const { x, y } = await widgetCenter(page, stats, 'button', label);
      const nextFrame = () => page.evaluate(() => new Promise<void>((resolve) => {
        requestAnimationFrame(() => requestAnimationFrame(() => resolve()));
      }));
      // Pace input with browser frames. Held and Stopped do not advance the piece frame count.
      await page.mouse.move(x, y);
      await nextFrame();
      await page.mouse.down();
      await nextFrame();
      await page.mouse.up();
    }

    test('Finite Module Completion Across Browser Frames', async ({ page }) => {
      const source = `--!strict
${finiteAccumulator}
return { draw = function(_ctx: UiContext): ()
    ui.button(string.format("Result %d", total))
    state.set("slice_total", total)
end }
`;
      // Observe from page load because the module can finish before a runner-side poll.
      await page.addInitScript((id) => {
        const w = window as any;
        const observe = () => {
          const stats: UiStats | undefined = w.caliperBlueprint?.debugState().page.uiPieces?.[id];
          if (stats?.state === 'held' && stats.heldMark && stats.frames === 0) {
            w.__heldBeforeFirstDraw = true;
          } else if (!stats?.frames) {
            requestAnimationFrame(observe);
          }
        };
        requestAnimationFrame(observe);
      }, panel);

      const fixture = uiFixture(instrument, panel, 'Sliced Luau', source, { slice_total: -1 });
      const { mock, consoleLines, pageErrors } = await openPiece(page, fixture);
      const complete = await waitUiStats(page, panel, {
        minFrames: 1, expectState: 'ready', expectErrorCard: false, expectStates: { slice_total: finiteTotal },
      }, consoleLines);
      expect(await page.evaluate(() => (window as any).__heldBeforeFirstDraw), 'Held before the first result').toBe(true);
      expect(complete.widgets.some((w) => w.label === `Result ${finiteTotal}`)).toBe(true);
      assertReadOnly(mock);
      expect(pageErrors).toEqual([]);
    });

    test('Finite Bound-Source Draw Across Browser Frames', async ({ page }) => {
      const step = 12;
      const value = 42;
      const initialProbeX = 9;
      const editedProbeX = 10;
      const label = `Bound input ${value}`;
      const source = `--!strict
return { draw = function(_ctx: UiContext): ()
    local probe_x = state.get("probe_x")
    local input = sources.tensor("input")
    if not input then error("expected bound input") end
    local value = input.values[1]
    -- The plain child contributes only the button's geometry.
    ui.area("body", 0.1, 0.1, 0.5, 0.5, function(): ()
        ui.button("Bound input " .. tostring(value))
    end)
    -- The accumulator runs at the top level of draw after the child callback returns.
    if state.get("bound_draw_total") == -1 then
        if type(probe_x) ~= "number" then error("expected numeric probe_x") end
        state.set("probe_x", probe_x)
        state.set("bound_draw_probe_x", probe_x)
        state.set("bound_draw_value", value)
        ${finiteAccumulator.replaceAll('\n', '\n        ')}
        state.set("bound_draw_total", total)
    end
end }
`;

      type DrawObservation = {
        held: boolean;
        premature: UiStats | null;
        edit: boolean;
        first: UiStats | null;
      };
      await page.addInitScript(({ id, label, editedProbeX }) => {
        const w = window as any;
        const observed: DrawObservation = { held: false, premature: null, edit: false, first: null };
        w.__boundDrawObservation = observed;
        const observe = () => {
          const facts = w.caliperBlueprint?.debugState().page;
          const stats: UiStats | undefined = facts?.uiPieces?.[id];
          if (stats?.partialFrame) observed.premature = stats;
          if (stats?.state === 'held' && stats.heldMark) {
            observed.held = true;
            observed.edit ||= facts.states.probe_x === editedProbeX;
            if (stats.frames !== 0 || stats.shownStep !== null || facts.states.bound_draw_probe_x !== -1 ||
                facts.states.bound_draw_value !== -1 || facts.states.bound_draw_total !== -1 ||
                stats.widgets.some((widget) => widget.label === label)) {
              observed.premature = stats;
            }
          }
          if (stats?.frames) observed.first = { ...stats, states: facts.states };
          else requestAnimationFrame(observe);
        };
        requestAnimationFrame(observe);
      }, { id: panel, label, editedProbeX });

      const fixture = uiFixture(instrument, panel, 'Sliced Luau', source, {
        probe_x: initialProbeX, bound_draw_probe_x: -1, bound_draw_value: -1, bound_draw_total: -1,
      });
      fixture.panels[panel].tensors = { input: { dtype: 'f32', shape: [1], values: [value] } };
      fixture.panels[panel].boundSources = [{ source: 'input', slot: 'input', state: 'ready', step }];
      const { mock, pageErrors } = await openPiece(page, fixture, async (args) => {
        if (args.known_blueprint !== 'b1' || fixture.frameVersion) return;
        await page.waitForFunction(() => (window as any).__boundDrawObservation?.held, null, { timeout: WAIT_MS });
        fixture.states.probe_x = editedProbeX;
        fixture.frameVersion = 2;
      });
      const match = await page.waitForFunction(() => {
        const observed = (window as any).__boundDrawObservation;
        return observed?.first ? observed : false;
      }, undefined, { timeout: WAIT_MS });
      const { held, premature, edit, first } = await match.jsonValue() as DrawObservation;
      await match.dispose();
      expect(held, 'Held before the first bound frame').toBe(true);
      expect(premature).toBeNull();
      expect(edit, 'The new snapshot moved the page state during Held').toBe(true);
      expect(first).toMatchObject({
        state: 'ready', sourcesBound: 1, sourcesReady: 1, shownStep: step, partialFrame: false, errorCard: false,
        states: { probe_x: editedProbeX, bound_draw_value: value, bound_draw_total: finiteTotal, bound_draw_probe_x: initialProbeX },
      });
      expect(first?.widgets.some((widget) => widget.kind === 'button' && widget.label === label)).toBe(true);
      assertReadOnly(mock);
      expect(pageErrors).toEqual([]);
    });

    test('Held Draw Output, Stop, and Fresh Restart', async ({ page }) => {
      const source = `--!strict
local marker = 0
local loop = false
return { draw = function(_ctx: UiContext): ()
    if ui.button("Set Marker") then
        marker += 1
    end
    local start = ui.button("Start Loop")
    local swatch = canvas.reserve("Result", 32, 32)
    local color = if loop then theme.rule elseif marker == 0 then theme.accent else theme.warning
    canvas.rect_filled(swatch.x, swatch.y, swatch.w, swatch.h, color)
    if loop then
        state.set("unfinished_write", true)
        while true do end
    end
    state.set("slice_marker", marker)
    -- Publish the click in this draw. The next draw runs the loop.
    loop = start
    state.set("loop_armed", loop)
end }
`;
      const fixture = uiFixture(instrument, panel, 'Sliced Luau', source, { slice_marker: -1, loop_armed: false, unfinished_write: false });
      const { mock, consoleLines, pageErrors } = await openPiece(page, fixture);
      const waitState = (state: string, expectStates?: Record<string, unknown>) =>
        waitUiStats(page, panel, { minFrames: 1, expectState: state, expectErrorCard: false, expectStates }, consoleLines);
      const initial = await waitState('ready', { slice_marker: 0 });
      const center = await widgetCenter(page, initial, 'canvas', 'Result');
      const clip = { x: Math.floor(center.x), y: Math.floor(center.y), width: 1, height: 1 };
      const swatch = async () => decodePng(await page.screenshot({ clip })).at(0, 0);
      const initialColor = await swatch();

      await clickControl(page, initial, 'Set Marker');
      const complete = await waitState('ready', { slice_marker: 1 });
      const completeColor = await swatch();
      expect(completeColor).not.toEqual(initialColor);

      await clickControl(page, complete, 'Start Loop');
      // A draw that began before mouse release can also be held.
      const held = await waitState('held', { loop_armed: true });
      expect(held.heldMark).toBe(true);
      expect(held.states.slice_marker).toBe(1);
      expect(held.states.unfinished_write).toBe(false);
      expect(await swatch()).toEqual(completeColor);

      const state = await pageState(page);
      expect(state.layoutLocked).toBe(false);
      const close: Rect = state.page.panels[panel].closeButton;
      const stop = held.widgets.find(w => w.kind === 'button' && w.label === 'Stop')!;
      expect(close).toBeDefined();
      expect(stop.rect[0] + stop.rect[2], 'Stop ends before Close').toBeLessThanOrEqual(close.x);
      const lock: Rect = state.page.layoutLockButton;
      const origin = await canvasOrigin(page);
      await page.mouse.click(origin.left + lock.x + lock.w / 2, origin.top + lock.y + lock.h / 2, { delay: 40 });
      await expect.poll(async () => (await pageState(page)).layoutLocked).toBe(true);
      const stillHeld = await waitState('held');
      expect(stillHeld.frames).toBe(held.frames);

      await clickControl(page, stillHeld, 'Stop');
      const stopped = await waitState('stopped');
      expect(stopped.frames).toBe(held.frames);
      expect(stopped.states.slice_marker).toBe(1);
      expect(stopped.states.unfinished_write).toBe(false);
      expect(await swatch()).toEqual(completeColor);

      await clickControl(page, stopped, 'Restart');
      const restarted = await waitState('ready', { slice_marker: 0, loop_armed: false });
      expect(restarted.states.unfinished_write).toBe(false);
      expect(await swatch()).toEqual(initialColor);
      assertReadOnly(mock);
      expect(pageErrors).toEqual([]);
    });

    test('Pre-Draw Module Loop and Source Replacement', async ({ page }) => {
      const source = `--!strict
local function initialize(): ()
    while true do end
end
initialize()
return { draw = function(_ctx: UiContext): ()
    state.set("first_output", "old module")
end }
`;
      const fixture = uiFixture(instrument, panel, 'Sliced Luau', source, { first_output: '' });
      const { mock, consoleLines, pageErrors } = await openPiece(page, fixture);
      const waitState = (state: string) =>
        waitUiStats(page, panel, { minFrames: 0, expectState: state, expectErrorCard: false }, consoleLines);
      const held = await waitState('held');
      expect(held.heldMark).toBe(true);
      expect(held.frames).toBe(0);
      expect(held.states.first_output).toBe('');

      await clickControl(page, held, 'Stop');
      const stopped = await waitState('stopped');
      expect(stopped.frames).toBe(0);
      expect(stopped.states.first_output).toBe('');

      await clickControl(page, stopped, 'Restart');
      const heldAgain = await waitState('held');
      expect(heldAgain.frames).toBe(0);

      // The next blueprint snapshot pins a different piece in the same panel.
      fixture.blueprintVersion = 2;
      fixture.panels[panel].source = `--!strict
return { draw = function(_ctx: UiContext): ()
    ui.button("Replacement")
    state.set("first_output", "replacement")
end }
`;
      const complete = await waitUiStats(page, panel, {
        minFrames: 1, expectState: 'ready', expectErrorCard: false, expectStates: { first_output: 'replacement' },
      }, consoleLines);
      expect(complete.widgets.some((w) => w.label === 'Replacement')).toBe(true);
      assertReadOnly(mock);
      expect(pageErrors).toEqual([]);
    });
  });

  test('piece sources and cross-panel picks work without write commands', async ({ page }, info) => {
    test.skip(info.project.name === 'canvas2d', 'UI pieces draw with WebGPU');
    if (!VIEWS_FILES.every((f) => fs.existsSync(path.join(WASM, f)))) {
      appSideMissing(info, `needs the WebAssembly views in ${WASM}`);
    }
    test.setTimeout(120_000);

    const pageErrors: string[] = [];
    const consoleLines: string[] = [];
    page.on('pageerror', (e) => pageErrors.push(e.message));
    page.on('console', (m) => consoleLines.push(`[${m.type()}] ${m.text()}`));

    const inspectorScript = `--!strict
local function draw(ctx: UiContext): ()
    if not ctx.viewer_only then
        error("expected viewer_only in browser")
    end
    local w = sources.tensor("weights")
    if w == nil or #w.shape ~= 2 or w.shape[1] ~= 2 or w.shape[2] ~= 2 or w.values[4] ~= 4.0 then
        error("unexpected tensor data")
    end
    local steps = w.steps
    if steps == nil or #steps ~= 2 or steps[1] ~= 0 or steps[2] ~= 12 then
        error("unexpected tensor row steps")
    end
    local tb = sources.table("metrics")
    if tb == nil or #tb.columns ~= 2 or #tb.rows ~= 2 or tb.rows[2][1] ~= "val" or tb.rows[2][2] ~= 0.5 then
        error("unexpected table data")
    end
    local r = sources.resource("scores")
    if r == nil or r.step ~= 12 or r.count ~= 2 or r.values[1].score ~= 0.75 or r.values[1][2] ~= 0.75 then
        error("unexpected resource data")
    end

    ui.text_mono(string.format("tensor=%dx%d table=%d res=%d", w.shape[1], w.shape[2], #tb.rows, r.count))
    if ui.button("Pick and Run", 140, 26) then
        picks.select({ index = 5, value = 0.75, fields = { score = 0.75 } })
        cmd.run("run.pause", { op = "pause" })
    end
end
return { draw = draw }
`;

    const followerScript = `--!strict
local function draw(_ctx: UiContext): ()
    local sel = picks.selection("inspector")
    local idx: number? = if sel ~= nil then sel.index else nil
    local score_state = state.get("selected_score")
    local score_num = if type(score_state) == "number" then tonumber(score_state) else nil
    if idx ~= nil and idx == 5 and score_num ~= nil then
        state.set("follower_pick", idx)
        ui.text_mono(string.format("picked=%d score=%.2f", idx, score_num))
    else
        ui.text_muted("waiting for pick")
    end
end
return { draw = draw }
`;

    const blueprint: Json = {
      caliper_blueprint: 4,
      instrument: { title: 'UI Sources and Picks' },
      panel: [
        {
          id: 'inspector',
          primitive: 'ui',
          title: 'Inspector',
          options: { select: { state: 'selected_score', field: 'score' } },
        },
        { id: 'follower', primitive: 'ui', title: 'Follower' },
      ],
      layout: { split: 'horizontal', ratio: 0.5, children: ['inspector', 'follower'] },
    };

    const scoreBytes = Buffer.alloc(16);
    scoreBytes.writeInt32LE(5, 0);
    scoreBytes.writeFloatLE(0.75, 4);
    scoreBytes.writeInt32LE(8, 8);
    scoreBytes.writeFloatLE(0.25, 12);
    const fixture: InstrumentFixture = {
      id: 'ui_sources_picks', blueprint, states: { selected_score: 0, follower_pick: -1 },
      cursor: { step: 12, first: 12, latest: 12, live: true, playing: false, speed: 1 },
      keptSteps: [12],
      panels: {
        inspector: { source: inspectorScript, tensors: { weights: {
          ...f32([1.0, 2.0, 3.0, 4.0], [2, 2]), steps: f64([0, 12]),
        } }, tables: { metrics: {
          columns: [{ name: 'split', type: 'VARCHAR' }, { name: 'loss', type: 'DOUBLE' }],
          rows: [['train', 1.25], ['val', 0.5]],
        } } },
        follower: { source: followerScript },
      },
      resources: [{
        key: 'inspector_prog/scores', first: 12, last: 12, versions: 1, keep: 1, stride: 8, bytes: 16,
        fields: [{ name: 'id', type: 'i32', offset: 0 }, { name: 'score', type: 'f32', offset: 4 }],
        at: { step: 12, count: 2, stride: 8, width: 0, height: 0, format: '', serial: 1, base64: scoreBytes.toString('base64') },
      }],
    };
    const mock = uiApp(fixture);
    await mockApp(page, mock, WASM);
    await page.setViewportSize({ width: 900, height: 500 });
    await openBlueprint(page, 'ui_sources_picks');

    const inspBefore = await waitUiStats(page, 'inspector', { minFrames: 3, expectErrorCard: false }, consoleLines);
    const folBefore = await waitUiStats(page, 'follower', { minFrames: 3, expectErrorCard: false }, consoleLines);
    expect(inspBefore.errorCard).toBe(false);
    expect(folBefore.errorCard).toBe(false);
    expect(inspBefore.commandsQueued ?? 0).toBe(0);

    const btn = inspBefore.widgets.find((w) => w.kind === 'button' && w.label === 'Pick and Run');
    expect(btn, 'Pick and Run button reported').toBeDefined();

    const box = await canvasOrigin(page);
    await page.mouse.click(box.left + btn!.rect[0] + btn!.rect[2] * 0.5, box.top + btn!.rect[1] + btn!.rect[3] * 0.5, { delay: 40 });
    await page.mouse.move(1, 1);

    await expect.poll(async () => (await pageState(page)).page.states.follower_pick, { timeout: WAIT_MS }).toBe(5);
    const { page: finalState } = await pageState(page);
    expect(finalState.states.selected_score).toBe(0.75);
    expect(finalState.uiPieces.inspector.errorCard).toBe(false);
    expect(finalState.uiPieces.inspector.commandsQueued).toBe(0);
    expect(finalState.picks.inspector.index).toBe(5);
    expect(finalState.uiPieces.follower.errorCard).toBe(false);

    const traceRows = 8_192;
    const traceClasses = 10;
    const traceShape = [traceRows, traceClasses];
    const traceValues = Float32Array.from({ length: traceRows * traceClasses }, (_, i) => i / 8 - 32);
    const traceSteps = Array.from({ length: traceRows }, (_, i) => 23 + 3 * i + Math.floor(i / 2));
    const traceScript = `--!strict
local checked = false
local function draw(_ctx: UiContext): ()
    ui.text("Retained Digit Trace")
    if checked then
        state.set("trace_checked", true)
        return
    end
    if sources.tensor_step("trajectory") ~= ${traceSteps[traceRows - 1]} or
       sources.tensor_generation == nil or sources.tensor_generation("trajectory") ~= 7 then
        error("unexpected retained trace binding")
    end
    local trace = sources.tensor("trajectory")
    if trace == nil or trace.dtype ~= "f32" or trace.truncated ~= false or trace.generation ~= 7 or
       #trace.shape ~= 2 or trace.shape[1] ~= ${traceRows} or trace.shape[2] ~= ${traceClasses} or
       #trace.values ~= ${traceValues.length} then
        error("unexpected retained trace tensor")
    end
    for i, value in ipairs(trace.values) do
        if value ~= (i - 1) / 8 - 32 then error("unexpected trace value at " .. tostring(i)) end
    end
    local steps = trace.steps
    if steps == nil or #steps ~= ${traceRows} then error("missing retained trace steps") end
    for i, step in ipairs(steps) do
        local row = i - 1
        if step ~= 23 + 3 * row + math.floor(row / 2) then
            error("unexpected trace step at " .. tostring(i))
        end
    end
    checked = true
    state.set("trace_checked", true)
end
return { draw = draw }
`;
    const trace = uiFixture('ui_full_trace', 'trace', 'Retained Digit Trace', traceScript, { trace_checked: false });
    trace.panels.trace.boundSources = [
      { source: 'digit_trajectory', slot: 'trajectory', state: 'ready', step: traceSteps[traceRows - 1] },
    ];
    trace.panels.trace.tensors = {
      trajectory: { ...f32(traceValues, traceShape), generation: 7, steps: f64(traceSteps) },
    };
    Object.assign(mock.snapshots, uiApp(trace).snapshots);
    await openBlueprint(page, 'ui_full_trace');
    const traceStats = await waitUiStats(page, 'trace', {
      minFrames: 1, expectErrorCard: false, expectStates: { trace_checked: true },
    }, consoleLines);
    expect(traceStats.state).toBe('ready');
    expect(traceStats.sourcesBound).toBe(1);
    expect(traceStats.sourcesReady).toBe(1);
    expect(traceStats.widgetsDrawn).toBeGreaterThan(0);

    assertReadOnly(mock);
    expect(pageErrors).toEqual([]);
  });

  test('interactive canvas pointer capture, wheel ownership, image, plot controls, and canvas-in-plot refusal', async ({ page }, info) => {
    test.skip(info.project.name === 'canvas2d', 'UI pieces draw with WebGPU');
    if (!VIEWS_FILES.every((f) => fs.existsSync(path.join(WASM, f)))) {
      appSideMissing(info, `needs the WebAssembly views in ${WASM}`);
    }
    test.setTimeout(180_000);

    const pageErrors: string[] = [];
    const consoleLines: string[] = [];
    page.on('pageerror', (e) => pageErrors.push(e.message));
    page.on('console', (m) => consoleLines.push(`[${m.type()}] ${m.text()}`));

    const interactScript = `--!strict

local prev_active: boolean = false
local recorded_plot_coords: boolean = false

local function draw(ctx: UiContext): ()
    local raw_pad_x: any = state.get("pad_x")
    local pad_x: number = if type(raw_pad_x) == "number" then raw_pad_x else 60
    local raw_pad_y: any = state.get("pad_y")
    local pad_y: number = if type(raw_pad_y) == "number" then raw_pad_y else 48
    local raw_pad_clicks: any = state.get("pad_clicks")
    local pad_clicks: number = if type(raw_pad_clicks) == "number" then raw_pad_clicks else 0
    local raw_pad_wheel: any = state.get("pad_wheel")
    local pad_wheel: number = if type(raw_pad_wheel) == "number" then raw_pad_wheel else 0
    local raw_pad_shift: any = state.get("pad_shift")
    local pad_shift: boolean = if type(raw_pad_shift) == "boolean" then raw_pad_shift else false
    local raw_release_count: any = state.get("release_count")
    local release_count: number = if type(raw_release_count) == "number" then raw_release_count else 0
    local raw_outside_seen: any = state.get("outside_seen")
    local outside_seen: boolean = if type(raw_outside_seen) == "boolean" then raw_outside_seen else false
    local raw_sel_tex: any = state.get("selected_tex")
    local selected_tex: number = if type(raw_sel_tex) == "number" then raw_sel_tex else -1
    local raw_picked_cell: any = state.get("picked_cell")
    local picked_cell: number = if type(raw_picked_cell) == "number" then raw_picked_cell else 0
    local raw_thresh: any = state.get("thresh")
    local cur_thresh: number = if type(raw_thresh) == "number" then raw_thresh else 1.5

    ui.text("Standalone Interaction")

    ui.row(function(): ()
        ui.scroll("outer_scroll", 270, 124, function(): ()
            local box, inp = canvas.reserve("pad", 220, 96)
            if inp.active ~= prev_active then
                prev_active = inp.active
                state.set("drag_active", inp.active)
            end
            if inp.active and (inp.x < 0 or inp.y < 0 or inp.x > box.w or inp.y > box.h) then
                if not outside_seen then
                    outside_seen = true
                    state.set("outside_seen", true)
                end
            end
            if not table.isfrozen(inp.buttons_clicked) or not table.isfrozen(inp.buttons_released) or
               not table.isfrozen(inp.buttons_down) or not table.isfrozen(inp.buttons_double_clicked) then
                error("CanvasInput buttons_* tables must be readonly")
            end
            if inp.buttons_released.left ~= inp.released or inp.buttons_clicked.left ~= inp.clicked or
               inp.buttons_down.left ~= inp.down or inp.buttons_double_clicked.left ~= inp.double_clicked then
                error("CanvasInput primary booleans diverged from buttons_*.left")
            end
            if inp.released then
                release_count = release_count + 1
                state.set("release_count", release_count)
            end
            if inp.clicked then
                pad_clicks = pad_clicks + 1
                pad_shift = inp.mods.shift
                pad_x = math.clamp(math.floor(inp.x + 0.5), 0, 220)
                pad_y = math.clamp(math.floor(inp.y + 0.5), 0, 96)
                state.set("pad_clicks", pad_clicks)
                state.set("pad_shift", pad_shift)
                state.set("pad_x", pad_x)
                state.set("pad_y", pad_y)
            end
            if inp.wheel ~= 0 then
                pad_wheel = math.floor((pad_wheel + inp.wheel) * 100.0 + 0.5) / 100.0
                state.set("pad_wheel", pad_wheel)
            end

            local bx = math.floor(box.x)
            local by = math.floor(box.y)
            local bw = math.floor(box.w)
            local bh = math.floor(box.h)
            canvas.rect_filled(bx, by, bw, bh, theme.deep)
            canvas.line(bx, by + pad_y, bx + bw, by + pad_y, theme.rule, 1.0)
            canvas.line(bx + pad_x, by, bx + pad_x, by + bh, theme.rule, 1.0)
            local marker_col = if pad_shift then theme.warning else theme.accent
            canvas.circle_filled(bx + pad_x, by + pad_y, 6.0, marker_col)
            canvas.rect(bx, by, bw, bh, theme.rule, 1.0)

            ui.dummy(10, 240)
        end)

        local digit_tensor = sources.tensor("digit")
        if digit_tensor ~= nil then
            local img_inp = ui.image("digit_img", digit_tensor, {
                width = 84,
                height = 84,
                colormap = "viridis",
                min = 0.0,
                max = 1.0,
                border = true,
            })
            local tx = img_inp.tex_x
            local ty = img_inp.tex_y
            if not table.isfrozen(img_inp.buttons_clicked) or not table.isfrozen(img_inp.buttons_down) or
               not table.isfrozen(img_inp.buttons_double_clicked) or not table.isfrozen(img_inp.buttons_released) then
                error("ImageInput buttons_* tables must be readonly")
            end
            if img_inp.buttons_clicked.left ~= img_inp.clicked or img_inp.buttons_down.left ~= img_inp.down or
               img_inp.buttons_double_clicked.left ~= img_inp.double_clicked or img_inp.buttons_released.left ~= img_inp.released then
                error("ImageInput primary booleans diverged from buttons_*.left")
            end
            if img_inp.clicked and tx ~= nil and ty ~= nil then
                selected_tex = ty * 28 + tx
                state.set("selected_tex", selected_tex)
            end
        end
    end)

    ui.text_mono(string.format(
        "pad=(%.0f,%.0f) clicks=%d rel=%d wheel=%.1f tex=%d cell=%d thresh=%.2f",
        pad_x, pad_y, pad_clicks, release_count, pad_wheel, selected_tex, picked_cell, cur_thresh
    ))

    if plot.begin("Confusion", { height = 240, x_min = 0, x_max = 4, y_min = 0, y_max = 4, legend = false }) then
        local mat = sources.tensor("matrix")
        if mat ~= nil then
            plot.heatmap("hm", mat, {
                colormap = "plasma",
                scale_min = 0,
                scale_max = 16,
                x_min = 0,
                x_max = 4,
                y_min = 0,
                y_max = 4,
            })
        end

        local next_thresh, drag_changed = plot.drag_line_x("thresh", cur_thresh, {
            color = theme.accent,
            thickness = 2.0,
        })
        if drag_changed then
            cur_thresh = next_thresh
            state.set("thresh", cur_thresh)
        end

        local p_clicked, px, py = plot.clicked("left")
        if p_clicked then
            local col = math.clamp(math.floor(px), 0, 3)
            local row = math.clamp(3 - math.floor(py), 0, 3)
            picked_cell = row * 4 + col
            state.set("picked_cell", picked_cell)
        end

        local sel_row = math.floor(picked_cell / 4)
        local sel_col = picked_cell % 4
        local cx0, cy0 = plot.plot_to_pixels(sel_col, 4 - sel_row)
        local cx1, cy1 = plot.plot_to_pixels(sel_col + 1, 3 - sel_row)
        plot.draw_rect(cx0, cy0, cx1 - cx0, cy1 - cy0, theme.line, 2.0)

        if not recorded_plot_coords and ctx.frame >= 2 then
            recorded_plot_coords = true
            local cpx, cpy = plot.plot_to_pixels(2.5, 2.5)
            local tpx, tpy = plot.plot_to_pixels(1.5, 1.5)
            local t2x, _ = plot.plot_to_pixels(2.8, 1.5)
            state.set("cell_px", math.floor(cpx + 0.5))
            state.set("cell_py", math.floor(cpy + 0.5))
            state.set("thresh_px", math.floor(tpx + 0.5))
            state.set("thresh_py", math.floor(tpy + 0.5))
            state.set("thresh_target_px", math.floor(t2x + 0.5))
        end

        plot.finish()
    end
end

return {
    draw = draw,
}
`;

    const canvasInPlotScript = `--!strict
local function draw(_ctx: UiContext): ()
    if plot.begin("NoCanvas", { height = 180 }) then
        local _box, _inp = canvas.reserve("illegal", 64, 64)
        plot.finish()
    end
end
return { draw = draw }
`;

    const digitVals: number[] = [];
    for (let y = 0; y < 28; y++) {
      for (let x = 0; x < 28; x++) {
        const dx = (x - 13.5) / 10.0;
        const dy = (y - 13.5) / 10.0;
        const r = Math.hypot(dx, dy);
        const ring = Math.exp(-(((r - 0.72) / 0.18) ** 2));
        const dot = Math.exp(-((r / 0.22) ** 2)) * 0.65;
        digitVals.push(Math.min(1.0, Math.max(0.0, ring + dot)));
      }
    }
    const matrixVals = [
      15.0, 2.0, 1.0, 0.5,
      1.5, 13.0, 3.5, 1.0,
      0.5, 2.5, 14.0, 2.0,
      1.0, 0.5, 3.0, 12.5,
    ];

    const interaction = uiFixture('ui_interact_standalone', 'interact', 'Interaction Surface', interactScript, {
        pad_x: 60,
        pad_y: 48,
        pad_clicks: 0,
        pad_wheel: 0,
        pad_shift: false,
        drag_active: false,
        release_count: 0,
        outside_seen: false,
        selected_tex: -1,
        picked_cell: 0,
        thresh: 1.5,
        cell_px: -1,
        cell_py: -1,
        thresh_px: -1,
        thresh_py: -1,
        thresh_target_px: -1,
      });
    interaction.panels.interact.tensors = { digit: f64(digitVals, [28, 28]), matrix: f64(matrixVals, [4, 4]) };
    const refusalFixture = uiFixture('ui_canvas_in_plot', 'panel', 'Canvas In Plot', canvasInPlotScript, {});
    const mock = uiApp(interaction, refusalFixture);
    await mockApp(page, mock, WASM);
    await page.setViewportSize({ width: 900, height: 640 });
    // Keep a strip outside the canvas but inside the browser for the captured drag.
    await page.addInitScript(() => {
      window.addEventListener('DOMContentLoaded', () => {
        const style = document.createElement('style');
        style.textContent = '#drawing canvas { margin-top: 42px; height: calc(100% - 42px) !important }';
        document.head.append(style);
      }, { once: true });
    });
    await openBlueprint(page, 'ui_interact_standalone');

    await page.waitForFunction(() => {
      const facts = (window as any).caliperBlueprint?.debugState()?.page;
      const ui = facts?.uiPieces?.interact;
      return Boolean(ui) && !ui.errorCard && ui.frames >= 4 && facts.states.cell_px > 0 &&
        facts.states.thresh_px > 0 && facts.states.thresh_target_px > facts.states.thresh_px;
    }, null, { timeout: WAIT_MS, polling: 100 });

    const initial = await waitUiStats(page, 'interact', { minFrames: 4, expectErrorCard: false }, consoleLines);
    expect(initial.errorCard).toBe(false);
    expect(initial.canvasPrimitivesDrawn).toBeGreaterThan(0);

    const padW = initial.widgets.find((w) => w.kind === 'canvas' && w.label === 'pad');
    const digitW = initial.widgets.find((w) => w.label === 'digit_img');
    const plotW = initial.widgets.find((w) => w.kind === 'plot' && w.label === 'Confusion');
    expect(padW, 'pad canvas widget reported').toBeDefined();
    expect(digitW, 'digit_img widget reported').toBeDefined();
    expect(plotW, 'Confusion plot widget reported').toBeDefined();

    const canvasBox = await canvasOrigin(page);
    expect(canvasBox.top).toBeGreaterThan(30);

    // 1. Drag starting inside pad canvas, moving completely outside <canvas>, and releasing outside.
    const padCenterX = canvasBox.left + padW!.rect[0] + padW!.rect[2] * 0.5;
    const padCenterY = canvasBox.top + padW!.rect[1] + padW!.rect[3] * 0.5;
    const outsideX = canvasBox.left + 20;
    const outsideY = 10;
    expect(outsideY).toBeLessThan(canvasBox.top - 10);

    await page.mouse.move(padCenterX, padCenterY);
    const beforeDrag = await waitUiStats(page, 'interact', { minFrames: initial.frames + 1, expectErrorCard: false }, consoleLines);
    await page.mouse.down();
    const whileActive = await waitUiStats(page, 'interact', {
      minFrames: beforeDrag.frames + 1,
      expectErrorCard: false,
      expectStates: { drag_active: true },
    }, consoleLines);
    expect(whileActive.states.drag_active).toBe(true);

    await page.mouse.move(outsideX, outsideY, { steps: 4 });
    const whileOutside = await waitUiStats(page, 'interact', {
      minFrames: whileActive.frames + 1,
      expectErrorCard: false,
      expectStates: { drag_active: true, outside_seen: true },
    }, consoleLines);
    expect(whileOutside.states.outside_seen).toBe(true);

    await page.mouse.up();
    const afterOutsideDrag = await waitUiStats(page, 'interact', {
      minFrames: whileOutside.frames + 1,
      expectErrorCard: false,
      expectStates: { drag_active: false, release_count: 1 },
    }, consoleLines);
    expect(afterOutsideDrag.states.drag_active).toBe(false);
    expect(afterOutsideDrag.states.release_count).toBe(1);
    expect(afterOutsideDrag.states.pad_clicks).toBe(0);

    // 2. Shift-click inside pad canvas.
    const padClickX = canvasBox.left + padW!.rect[0] + 150;
    const padClickY = canvasBox.top + padW!.rect[1] + 60;
    await pacedClick(page, 'interact', padClickX, padClickY, consoleLines, { shift: true });
    const afterShiftClick = await waitUiStats(page, 'interact', {
      minFrames: afterOutsideDrag.frames + 2,
      expectErrorCard: false,
      expectStates: { pad_clicks: 1, pad_shift: true, pad_x: 150, pad_y: 60 },
    }, consoleLines);
    expect(afterShiftClick.states.pad_shift).toBe(true);

    // 3. Wheel scroll over pad inside ui.scroll: pad captures wheel, outer ui.scroll does NOT scroll.
    const padTopBeforeWheel = afterShiftClick.widgets.find((w) => w.kind === 'canvas' && w.label === 'pad')!.rect[1];
    await page.mouse.wheel(0, 200);
    const afterWheel = await waitUiStats(page, 'interact', {
      minFrames: afterShiftClick.frames + 1,
      expectErrorCard: false,
      expectStates: { pad_wheel: -2 },
    }, consoleLines);
    const padTopAfterWheel = afterWheel.widgets.find((w) => w.kind === 'canvas' && w.label === 'pad')!.rect[1];
    expect(padTopAfterWheel).toBe(padTopBeforeWheel);

    // 4. Click 28x28 ui.image at center of texel (14, 10) -> selected_tex = 10 * 28 + 14 = 294.
    const digClickX = canvasBox.left + digitW!.rect[0] + 43;
    const digClickY = canvasBox.top + digitW!.rect[1] + 31;
    await pacedClick(page, 'interact', digClickX, digClickY, consoleLines);
    const afterDigit = await waitUiStats(page, 'interact', {
      minFrames: afterWheel.frames + 2,
      expectErrorCard: false,
      expectStates: { selected_tex: 294 },
    }, consoleLines);
    expect(afterDigit.states.selected_tex).toBe(294);

    // 5. Click cell (row = 1, col = 2) in Confusion plot -> picked_cell = 6.
    const cellPx = Number(initial.states.cell_px);
    const cellPy = Number(initial.states.cell_py);
    await pacedClick(page, 'interact', canvasBox.left + cellPx, canvasBox.top + cellPy, consoleLines);
    const afterPlotClick = await waitUiStats(page, 'interact', {
      minFrames: afterDigit.frames + 2,
      expectErrorCard: false,
      expectStates: { picked_cell: 6 },
    }, consoleLines);
    expect(afterPlotClick.states.picked_cell).toBe(6);

    // 6. Drag plot.drag_line_x("thresh") from x = 1.5 toward x = 2.8.
    const threshPx = Number(initial.states.thresh_px);
    const threshPy = Number(initial.states.thresh_py);
    const threshTargetPx = Number(initial.states.thresh_target_px);
    await page.mouse.move(canvasBox.left + threshPx, canvasBox.top + threshPy);
    const beforeThreshDrag = await waitUiStats(page, 'interact', { minFrames: afterPlotClick.frames + 1, expectErrorCard: false }, consoleLines);
    await page.mouse.down();
    const threshHeld = await waitUiStats(page, 'interact', { minFrames: beforeThreshDrag.frames + 1, expectErrorCard: false }, consoleLines);
    await page.mouse.move(canvasBox.left + threshTargetPx, canvasBox.top + threshPy, { steps: 6 });
    await waitUiStats(page, 'interact', { minFrames: threshHeld.frames + 2, expectErrorCard: false }, consoleLines);
    await page.mouse.up();

    await page.waitForFunction(() => {
      const facts = (window as any).caliperBlueprint?.debugState()?.page;
      const ui = facts?.uiPieces?.interact;
      return Boolean(ui) && !ui.errorCard && facts.states.thresh > 2.2;
    }, null, { timeout: WAIT_MS, polling: 100 });
    const afterThreshDrag = await waitUiStats(page, 'interact', { minFrames: 1, expectErrorCard: false }, consoleLines);
    expect(Number(afterThreshDrag.states.thresh)).toBeGreaterThan(2.2);
    expect(afterThreshDrag.errorCard).toBe(false);

    // 7. Refusal card (program.ui_error) when canvas.reserve is called inside plot.begin.
    await openBlueprint(page, 'ui_canvas_in_plot');
    const refusal = await waitUiStats(page, 'panel', {
      minFrames: 0,
      expectErrorCard: true,
      expectCodes: [PROGRAM_UI_ERROR],
    }, consoleLines);
    expect(refusal.errorCard).toBe(true);
    expect(refusal.code).toBe(PROGRAM_UI_ERROR);

    assertReadOnly(mock);
    expect(pageErrors).toEqual([]);
  });

  test('2-D vector canvas handles hit-testing, nested transforms, local_pointer drag, and invalid option refusal', async ({ page }, info) => {
    test.skip(info.project.name === 'canvas2d', 'UI pieces draw with WebGPU');
    if (!VIEWS_FILES.every((f) => fs.existsSync(path.join(WASM, f)))) {
      appSideMissing(info, `needs the WebAssembly views in ${WASM}`);
    }
    test.setTimeout(180_000);

    const pageErrors: string[] = [];
    const consoleLines: string[] = [];
    page.on('pageerror', (e) => pageErrors.push(e.message));
    page.on('console', (m) => consoleLines.push(`[${m.type()}] ${m.text()}`));

    const vectorScript = `--!strict

local dragging_knob: boolean = false

local function draw(_ctx: UiContext): ()
    local raw_kx: any = state.get("knob_x")
    local knob_x: number = if type(raw_kx) == "number" then raw_kx else 60
    local raw_ky: any = state.get("knob_y")
    local knob_y: number = if type(raw_ky) == "number" then raw_ky else 40
    local raw_sel: any = state.get("picked_shape")
    local picked_shape: string = if type(raw_sel) == "string" then raw_sel else "none"
    local raw_drags: any = state.get("drag_done")
    local drag_done: number = if type(raw_drags) == "number" then raw_drags else 0
    local raw_dx: any = state.get("drag_dx")
    local drag_dx: number = if type(raw_dx) == "number" then raw_dx else 0
    local raw_dy: any = state.get("drag_dy")
    local drag_dy: number = if type(raw_dy) == "number" then raw_dy else 0

    ui.text("Standalone Vector Surface")
    local inp = canvas.begin("vec_box", 420, 220)
    canvas.rect_filled(0, 0, 420, 220, theme.deep)

    -- Evenodd holed square: outer [20..120, 20..120], inner hole [45..95, 45..95]
    canvas.rect_filled(20, 20, 100, 100, theme.plate, { id = "back_plate" })
    canvas.begin_path()
    canvas.move_to(20, 20)
    canvas.line_to(120, 20)
    canvas.line_to(120, 120)
    canvas.line_to(20, 120)
    canvas.close_path()
    canvas.move_to(45, 45)
    canvas.line_to(95, 45)
    canvas.line_to(95, 95)
    canvas.line_to(45, 95)
    canvas.close_path()
    canvas.fill(theme.accent, { rule = "evenodd", id = "donut_ring" })

    -- Cubic & quadratic Bezier strokes + aligned text
    canvas.bezier_cubic(20, 175, 90, 130, 150, 205, 220, 175, theme.warning, 5.0, { cap = "round", join = "round", id = "bezier_c" })
    canvas.bezier_quad(240, 180, 300, 130, 380, 180, theme.status_run, 4.0, { cap = "square", join = "bevel", id = "bezier_q" })
    canvas.text(70, 70, "HOLE", theme.text, { mono = true, size = 12, align_x = 0.5, align_y = 0.5 })

    -- Translated + scaled draggable knob: local (60, 40) -> canvas (140 + 120, 20 + 80) = (260, 100)
    canvas.push_transform()
    canvas.translate(140, 20)
    canvas.scale(2.0, 2.0)
    local lp = canvas.local_pointer()
    if lp.pressed and inp.hit == "knob" then
        dragging_knob = true
    end
    if dragging_knob and lp.dragging then
        local nx = math.clamp(math.floor(lp.x + 0.5), 10, 130)
        local ny = math.clamp(math.floor(lp.y + 0.5), 10, 90)
        if nx ~= knob_x or ny ~= knob_y then
            knob_x = nx
            knob_y = ny
            state.set("knob_x", knob_x)
            state.set("knob_y", knob_y)
        end
    elseif dragging_knob and lp.released then
        dragging_knob = false
        knob_x = math.clamp(math.floor(lp.x + 0.5), 10, 130)
        knob_y = math.clamp(math.floor(lp.y + 0.5), 10, 90)
        drag_done = drag_done + 1
        drag_dx = math.floor(lp.drag_x + 0.5)
        drag_dy = math.floor(lp.drag_y + 0.5)
        state.set("knob_x", knob_x)
        state.set("knob_y", knob_y)
        state.set("drag_done", drag_done)
        state.set("drag_dx", drag_dx)
        state.set("drag_dy", drag_dy)
    end
    canvas.circle_filled(knob_x, knob_y, 12, theme.warning, { id = "knob", hit_padding = 4 })
    canvas.pop_transform()

    local live = canvas.hit()
    local done = canvas.finish()
    if live ~= done then
        error("canvas.hit() diverged from canvas.finish()")
    end
    if inp.clicked and done ~= nil then
        picked_shape = done
        state.set("picked_shape", picked_shape)
    end
    ui.text_mono(string.format("sel=%s knob=(%.0f,%.0f) done=%d d=(%.0f,%.0f)", picked_shape, knob_x, knob_y, drag_done, drag_dx, drag_dy))
end

return { draw = draw }
`;

    const badJoinScript = `--!strict
local function draw(_ctx: UiContext): ()
    canvas.begin("bad_vec", 120, 80)
    canvas.line(10, 10, 80, 40, theme.accent, 2.0, { join = "sharp" })
    canvas.finish()
end
return { draw = draw }
`;

    const vector = uiFixture('ui_vector_standalone', 'vec', 'Vector Surface', vectorScript, {
      knob_x: 60,
      knob_y: 40,
      picked_shape: 'none',
      drag_done: 0,
      drag_dx: 0,
      drag_dy: 0,
    });
    const refusal = uiFixture('ui_vector_bad_join', 'panel', 'Bad Vector Opts', badJoinScript, {});
    const mock = uiApp(vector, refusal);

    await mockApp(page, mock, WASM);
    await page.setViewportSize({ width: 800, height: 600 });
    await openBlueprint(page, 'ui_vector_standalone');

    const init = await waitUiStats(page, 'vec', { minFrames: 3, expectErrorCard: false }, consoleLines);
    expect(init.errorCard).toBe(false);
    expect(init.canvasPrimitivesDrawn).toBeGreaterThan(0);

    const vecW = init.widgets.find((w) => w.kind === 'canvas' && w.label === 'vec_box');
    expect(vecW, 'vec_box canvas widget reported').toBeDefined();

    const cbox = await canvasOrigin(page);

    // 1. Click center of evenodd hole (70, 70): misses donut_ring and hits back_plate underneath.
    await pacedClick(page, 'vec', cbox.left + vecW!.rect[0] + 70, cbox.top + vecW!.rect[1] + 70, consoleLines);
    const afterHole = await waitUiStats(page, 'vec', {
      minFrames: init.frames + 2,
      expectErrorCard: false,
      expectStates: { picked_shape: 'back_plate' },
    }, consoleLines);
    expect(afterHole.states.picked_shape).toBe('back_plate');

    // 2. Click on filled rim of donut_ring (30, 30): hits donut_ring.
    await pacedClick(page, 'vec', cbox.left + vecW!.rect[0] + 30, cbox.top + vecW!.rect[1] + 30, consoleLines);
    const afterRim = await waitUiStats(page, 'vec', {
      minFrames: afterHole.frames + 2,
      expectErrorCard: false,
      expectStates: { picked_shape: 'donut_ring' },
    }, consoleLines);
    expect(afterRim.states.picked_shape).toBe('donut_ring');

    // 3. Drag knob inside translate(140, 20) + scale(2.0): canvas (260, 100) -> (310, 130) (+50, +30 px = +25, +15 local).
    const startX = cbox.left + vecW!.rect[0] + 260;
    const startY = cbox.top + vecW!.rect[1] + 100;
    const endX = cbox.left + vecW!.rect[0] + 310;
    const endY = cbox.top + vecW!.rect[1] + 130;

    await page.mouse.move(startX, startY);
    const hoveredKnob = await waitUiStats(page, 'vec', { minFrames: afterRim.frames + 2, expectErrorCard: false }, consoleLines);
    await page.mouse.down();
    const pressedKnob = await waitUiStats(page, 'vec', { minFrames: hoveredKnob.frames + 2, expectErrorCard: false }, consoleLines);
    await page.mouse.move(endX, endY, { steps: 5 });
    const draggedKnob = await waitUiStats(page, 'vec', {
      minFrames: pressedKnob.frames + 2,
      expectErrorCard: false,
      expectStates: { knob_x: 85, knob_y: 55 },
    }, consoleLines);
    await page.mouse.up();
    const afterKnob = await waitUiStats(page, 'vec', {
      minFrames: draggedKnob.frames + 2,
      expectErrorCard: false,
      expectStates: { knob_x: 85, knob_y: 55, drag_done: 1, drag_dx: 25, drag_dy: 15 },
    }, consoleLines);
    expect(afterKnob.states.drag_done).toBe(1);
    expect(afterKnob.states.drag_dx).toBe(25);
    expect(afterKnob.states.drag_dy).toBe(15);

    // 4. Unknown StrokeOpts.join triggers Sternbild program.ui_error refusal card cleanly.
    await openBlueprint(page, 'ui_vector_bad_join');
    const badStats = await waitUiStats(page, 'panel', {
      minFrames: 0,
      expectErrorCard: true,
      expectCodes: [PROGRAM_UI_ERROR],
    }, consoleLines);
    expect(badStats.errorCard).toBe(true);
    expect(badStats.code).toBe(PROGRAM_UI_ERROR);

    assertReadOnly(mock);
    expect(pageErrors).toEqual([]);
  });
});
