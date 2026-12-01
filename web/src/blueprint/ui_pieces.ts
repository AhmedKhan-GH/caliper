// The UI pieces of `primitive = "ui"` panels in the browser's blueprint page:
// Luau UI scripts that the app gives a viewer through panel.data, drawn by the
// WebAssembly views (web/wasm) in feed "ui" mode over each panel's content.
//
// Each mounted panel runs its own caliper-views.wasm instance with Dear ImGui,
// ImPlot, and the sandboxed Luau VM inside <div data-panel="..."> positioned
// directly over frame.content. When WebGPU is unavailable (canvas2d), no WASM
// module is mounted and the page draws a clean Canvas 2D state notice instead.
//
// Viewer origin isolation: local interactions (state.set inside ui.luau) stay
// local to the browser page in the shared localState map and propagate to every
// mounted UI piece and scene ProgramViews instance without sending any HTTP
// write command to the app.

import { HTTP_API_PREFIX } from '../versions.gen.js';
import type { PanelProgress } from './draw.js';
import type { Rect } from './layout.js';
import type { Blueprint, BlueprintPanel, CursorInfo, UiPieceDescriptor, UiPiecePayload, UiPiecePick } from './types.js';

export interface ModuleUiWidget {
  kind: string;
  label: string;
  rect: [number, number, number, number];
}

/** What the module publishes on Module["caliperStats"]["ui"]. */
export interface ModuleUiStats {
  id: string;
  state: string;
  code: string;
  message: string;
  line: number;
  frames: number;
  stepsUsed: number;
  memoryBytes: number;
  widgetsDrawn: number;
  plotPointsDrawn: number;
  canvasPrimitivesDrawn?: number;
  commandsQueued?: number;
  errorCard: boolean;
  stateValues: Record<string, unknown>;
  cursorState?: CursorInfo;
  pickValue?: UiPiecePick | null;
  selections?: Record<string, UiPiecePick>;
  widgets: ModuleUiWidget[];
}

export interface UiPanelState {
  kind: 'error' | 'empty';
  label: string;
  detail: string;
}

interface UiHandle {
  canvas: HTMLCanvasElement;
  ready: Promise<void>;
  readonly stats: { ui?: string | ModuleUiStats; [k: string]: unknown };
  feedUiPiece(piece: UiPieceDescriptor | null): boolean;
  feedUiData(data: {
    series: Record<string, unknown>;
    tensors: Record<string, unknown>;
    tables: Record<string, unknown>;
    resources: Record<string, unknown>;
    selections: Record<string, unknown>;
    step: number | null;
    cursor?: CursorInfo;
  }): boolean;
  feedUiState(state: Record<string, unknown>): boolean;
  destroy(): void;
}

interface Loader {
  mountCaliperViews(container: HTMLElement, options: Record<string, unknown>): Promise<UiHandle>;
  preloadCaliperViews?(assetBase?: string, assetQuery?: string): Promise<unknown>;
}

/** A state or selection reference in a program's params (blueprint version 4). */
type ParamRef = { state?: string; selection?: string; field?: string };

class UiMount {
  readonly box: HTMLDivElement;
  handle: UiHandle | null = null;
  ready = false;
  failed = '';
  webgpuUnavailable = false;
  starting: Promise<void> | null = null;
  stage = 'idle';
  stageLabel = '';
  stageDone: number | null = null;
  stageTotal: number | null = null;
  startedAtMs = 0;
  payload: UiPiecePayload | null = null;
  lastPieceJson = '';
  lastDataJson = '';
  lastStateJson = '';

  constructor(readonly panel: string, area: HTMLElement) {
    this.box = document.createElement('div');
    this.box.dataset.panel = panel;
    this.box.style.position = 'absolute';
    this.box.style.display = 'none';
    area.append(this.box);
  }
}

/** Snaps `target` to the nearest kept step in a sorted list (older step on a tie, matching StepHistory). */
function nearestKeptStep(steps: number[], target: number): number {
  let best = steps[0];
  let bestDist = Math.abs(steps[0] - target);
  for (let i = 1; i < steps.length; i++) {
    const d = Math.abs(steps[i] - target);
    if (d < bestDist || (d === bestDist && steps[i] < best)) {
      best = steps[i];
      bestDist = d;
    }
  }
  return best;
}

export class UiPieceViews {
  private readonly mounts = new Map<string, UiMount>();
  private loader: Promise<Loader> | null = null;
  private gpuAvailable: Promise<boolean> | null = null;
  private blueprint: Blueprint | null = null;
  private localCursor: { step: number; live: boolean; playing: boolean; speed: number } | null = null;
  /** Page-local picks emitted by UI pieces (null marks a cleared selection). */
  readonly localPicks: Record<string, UiPiecePick | null> = {};

  constructor(
    private readonly area: HTMLElement,
    private readonly base: URL,
    private readonly token: string,
    readonly localState: Record<string, unknown>,
    private readonly onLocalStateChange: () => void,
    private readonly onChange: () => void,
    private readonly programPicks: Record<string, unknown> = {},
    private readonly onLocalCursorChange?: (cursor: CursorInfo) => void,
  ) {}

  clearCursor(): void {
    this.localCursor = null;
  }

  setBlueprint(blueprint: Blueprint | null): void {
    this.blueprint = blueprint;
    for (const [id, m] of this.mounts) {
      if (!blueprint?.panel?.some((p) => p.id === id && p.primitive === 'ui')) {
        m.handle?.destroy();
        m.box.remove();
        this.mounts.delete(id);
      }
    }
  }

  private load(): Promise<Loader> {
    if (!this.loader) {
      const url = new URL(`/${HTTP_API_PREFIX}/blueprint/caliper-views-loader.js?token=${encodeURIComponent(this.token)}`, this.base).href;
      this.loader = import(/* @vite-ignore */ url) as Promise<Loader>;
      this.loader.catch(() => { this.loader = null; });
    }
    return this.loader;
  }

  /** Receives panel.data's UI piece payload for a `primitive = "ui"` panel. */
  update(panel: BlueprintPanel, payload: UiPiecePayload): void {
    let m = this.mounts.get(panel.id);
    if (!m) {
      m = new UiMount(panel.id, this.area);
      this.mounts.set(panel.id, m);
    }
    m.payload = payload;
    const piece = payload.ui_piece;
    if (!piece) {
      m.box.style.display = 'none';
      if (m.handle && m.lastPieceJson !== 'null' && m.handle.feedUiPiece(null)) {
        m.lastPieceJson = 'null';
      }
      return;
    }
    if (piece.state === 'review') {
      // Never send source to WASM while the foreign piece awaits review.
      m.box.style.display = 'none';
      return;
    }
    const hasGpu = Boolean((navigator as { gpu?: unknown }).gpu);
    if (!hasGpu) {
      m.webgpuUnavailable = true;
      m.failed = 'UI pieces require WebGPU in the browser.';
      m.box.style.display = 'none';
      return;
    }
    if (!m.handle && !m.starting && !m.failed) {
      m.starting = this.start(m, panel);
    }
    if (m.handle) {
      this.feed(m);
    }
  }

  private checkWebGpu(): Promise<boolean> {
    if (!this.gpuAvailable) {
      const gpu = (navigator as { gpu?: { requestAdapter?: () => Promise<unknown | null> } }).gpu;
      if (!gpu) {
        this.gpuAvailable = Promise.resolve(false);
      } else if (typeof gpu.requestAdapter === 'function') {
        this.gpuAvailable = gpu.requestAdapter().then((adapter) => adapter !== null, () => false);
      } else {
        this.gpuAvailable = Promise.resolve(true);
      }
    }
    return this.gpuAvailable;
  }

  private async start(m: UiMount, panel: BlueprintPanel): Promise<void> {
    m.startedAtMs = performance.now();
    m.stage = 'script';
    m.stageLabel = 'Loading renderer script';
    m.stageDone = 1;
    m.stageTotal = 3;
    this.onChange();
    try {
      if (!(await this.checkWebGpu())) {
        m.webgpuUnavailable = true;
        m.failed = 'UI pieces require WebGPU in the browser.';
        m.stage = 'idle';
        m.box.style.display = 'none';
        return;
      }
      const loader = await this.load();
      const assetBase = new URL(`/${HTTP_API_PREFIX}/blueprint/`, this.base).href;
      const assetQuery = `?token=${encodeURIComponent(this.token)}`;
      m.stage = 'wasm';
      m.stageLabel = 'Loading WebAssembly module';
      m.stageDone = 2;
      m.stageTotal = 3;
      this.onChange();
      if (typeof loader.preloadCaliperViews === 'function') {
        await loader.preloadCaliperViews(assetBase, assetQuery);
      }
      m.stage = 'webgpu';
      m.stageLabel = 'Initializing WebGPU';
      m.stageDone = 3;
      m.stageTotal = 3;
      this.onChange();
      m.handle = await loader.mountCaliperViews(m.box, {
        view: panel.id,
        kind: 'ui',
        header: false,
        feed: 'ui',
        assetBase,
        assetQuery,
        onUiState: (id: string, value: unknown) => this.onUiState(panel.id, id, value),
        onUiPick: (pick: UiPiecePick | null) => this.onUiPick(panel.id, pick),
        onUiCursor: (cursor: CursorInfo) => this.onUiCursor(panel.id, cursor),
      });
      void m.handle.ready.then(() => {
        m.ready = true;
        m.stage = 'first_frame';
        m.stageLabel = 'Waiting for first frame';
        m.stageDone = null;
        m.stageTotal = null;
        this.feed(m);
        this.onChange();
      });
    } catch (e) {
      m.failed = e instanceof Error ? e.message : String(e);
      m.stage = 'error';
      m.stageLabel = 'Renderer error';
    } finally {
      m.starting = null;
      this.onChange();
    }
  }

  /** Numeric params bound to blueprint state, cursor, or selection keys, overridden by page-local values. */
  private localParams(programId: string, cursor?: CursorInfo): Record<string, number> {
    const out: Record<string, number> = {};
    const prog = this.blueprint?.program?.find((p) => p.id === programId);
    for (const [name, place] of Object.entries(prog?.params ?? {})) {
      if (!place || typeof place !== 'object') continue;
      const r = place as ParamRef;
      let v: unknown;
      if (r.state === 'cursor' && cursor) {
        if (r.field === 'live') v = cursor.live;
        else if (r.field === 'first') v = cursor.first;
        else if (r.field === 'latest') v = cursor.latest;
        else if (r.field === 'playing') v = cursor.playing;
        else if (r.field === 'speed') v = cursor.speed;
        else if (!r.field || r.field === 'step') v = cursor.live && cursor.has_history ? cursor.latest : cursor.step;
      } else if (r.state !== undefined) {
        v = this.localState[r.state];
      } else if (r.selection !== undefined) {
        const pick = r.selection in this.localPicks
          ? this.localPicks[r.selection]
          : (this.programPicks[r.selection] as UiPiecePick | undefined);
        if (pick) {
          v = r.field
            ? (pick.fields && r.field in pick.fields ? pick.fields[r.field] : (pick as Record<string, unknown>)[r.field])
            : (pick.item ?? pick.index);
        }
      }
      if (typeof v === 'number' && Number.isFinite(v)) out[name] = v;
      else if (typeof v === 'boolean') out[name] = v ? 1 : 0;
    }
    return out;
  }

  /** Merges server-reported cursor_info with any page-local cursor scrub override. */
  private mergeCursor(base: CursorInfo | undefined, fallbackStep: number | null): CursorInfo | undefined {
    if (!base && !this.localCursor) return undefined;
    const steps = Array.isArray(base?.steps) ? base.steps.filter((s) => typeof s === 'number' && Number.isFinite(s)) : [];
    const hasHistory = Boolean(base?.has_history || steps.length > 0);
    const first = typeof base?.first === 'number' && Number.isFinite(base.first) ? base.first : (steps.length ? steps[0] : 0);
    const latest = typeof base?.latest === 'number' && Number.isFinite(base.latest) ? base.latest : (steps.length ? steps[steps.length - 1] : (fallbackStep ?? 0));
    let step = typeof base?.step === 'number' && Number.isFinite(base.step) ? base.step : (fallbackStep ?? latest);
    let live = typeof base?.live === 'boolean' ? base.live : true;
    let playing = typeof base?.playing === 'boolean' ? base.playing : false;
    let speed = typeof base?.speed === 'number' && Number.isFinite(base.speed) && base.speed > 0 ? base.speed : 10;

    if (this.localCursor) {
      live = this.localCursor.live;
      playing = this.localCursor.playing;
      speed = this.localCursor.speed;
      if (live && hasHistory) {
        step = latest;
      } else if (live) {
        step = typeof base?.step === 'number' && Number.isFinite(base.step) ? base.step : this.localCursor.step;
      } else if (steps.length > 0) {
        step = nearestKeptStep(steps, this.localCursor.step);
      } else {
        step = this.localCursor.step;
      }
    }
    return { step, first, latest, live, playing, speed, has_history: hasHistory, steps };
  }

  /** Pushes changed state, data, and piece payloads into a mounted WASM instance. */
  private feed(m: UiMount): void {
    const h = m.handle;
    const payload = m.payload;
    if (!h || !payload) return;
    const piece = payload.ui_piece;
    if (!piece || piece.state === 'review') return;

    const mergedState: Record<string, unknown> = { ...(payload.states ?? {}), ...this.localState };
    const stateJson = JSON.stringify(mergedState);
    if (m.lastStateJson !== stateJson && h.feedUiState(mergedState)) {
      m.lastStateJson = stateJson;
    }

    const mergedSelections: Record<string, unknown> = { ...(piece.selections ?? {}) };
    for (const [pid, p] of Object.entries(this.programPicks)) {
      if (p && typeof p === 'object') mergedSelections[pid] = p;
    }
    for (const [pid, p] of Object.entries(this.localPicks)) {
      if (p === null) delete mergedSelections[pid];
      else mergedSelections[pid] = p;
    }

    const effectiveCursor = this.mergeCursor(payload.cursor_info, payload.step ?? null);
    const effectiveStep = effectiveCursor
      ? (effectiveCursor.live && effectiveCursor.has_history ? effectiveCursor.latest : effectiveCursor.step)
      : (payload.step ?? null);

    const dataObj: Parameters<UiHandle['feedUiData']>[0] = {
      series: payload.series ?? {},
      tensors: payload.tensors ?? {},
      tables: payload.tables ?? {},
      resources: piece.resources ?? {},
      selections: mergedSelections,
      step: effectiveStep,
      ...(effectiveCursor ? { cursor: effectiveCursor } : {}),
    };
    const dataJson = JSON.stringify(dataObj);
    if (m.lastDataJson !== dataJson && h.feedUiData(dataObj)) {
      m.lastDataJson = dataJson;
    }

    const mergedParams = { ...(piece.params ?? {}), ...this.localParams(piece.id, effectiveCursor) };
    const { resources: _res, selections: _sel, ...pieceBase } = piece;
    const effectivePiece: UiPieceDescriptor = { ...pieceBase, params: mergedParams };
    const pieceJson = JSON.stringify(effectivePiece);
    if (m.lastPieceJson !== pieceJson && h.feedUiPiece(effectivePiece)) {
      m.lastPieceJson = pieceJson;
    }
  }

  /** Pushes updated shared localState and localPicks to every mounted UI piece. */
  syncStates(): void {
    for (const m of this.mounts.values()) {
      if (!m.handle || !m.payload || !m.payload.ui_piece || m.payload.ui_piece.state === 'review') continue;
      this.feed(m);
    }
  }

  private onUiState(_panelId: string, stateId: string, value: unknown): void {
    this.localState[stateId] = value;
    this.syncStates();
    this.onLocalStateChange();
    this.onChange();
  }

  private onUiCursor(_panelId: string, cursor: CursorInfo): void {
    const speed = typeof cursor.speed === 'number' && Number.isFinite(cursor.speed) && cursor.speed > 0 ? cursor.speed : 10;
    this.localCursor = {
      step: typeof cursor.step === 'number' && Number.isFinite(cursor.step) ? Math.trunc(cursor.step) : 0,
      live: Boolean(cursor.live),
      playing: Boolean(cursor.playing),
      speed,
    };
    this.syncStates();
    this.onLocalCursorChange?.(cursor);
    this.onChange();
  }

  private onUiPick(panelId: string, pick: UiPiecePick | null): void {
    this.localPicks[panelId] = pick;
    if (pick) {
      const panel = this.blueprint?.panel?.find((p) => p.id === panelId);
      const sel = panel?.options?.select;
      if (sel?.state && sel.field && (!sel.entity || pick.entity === sel.entity)) {
        const val = pick.fields && sel.field in pick.fields
          ? pick.fields[sel.field]
          : (pick as Record<string, unknown>)[sel.field];
        if (val !== undefined && val !== null) {
          this.localState[sel.state] = val;
        }
      }
    }
    this.syncStates();
    this.onLocalStateChange();
    this.onChange();
  }

  /** Places a UI panel's module canvas over its content, or hides it when not shown. */
  place(panelId: string, content: Rect | null): void {
    const m = this.mounts.get(panelId);
    if (!m) return;
    const s = m.box.style;
    if (!content || content.w < 1 || content.h < 1) {
      s.display = 'none';
      return;
    }
    s.display = 'block';
    s.left = `${content.x}px`;
    s.top = `${content.y}px`;
    s.width = `${content.w}px`;
    s.height = `${content.h}px`;
  }

  hideAll(except: Set<string>): void {
    for (const [id, m] of this.mounts) {
      if (!except.has(id)) m.box.style.display = 'none';
    }
  }

  has(panelId: string): boolean {
    return !!this.mounts.get(panelId)?.payload?.ui_piece;
  }

  private moduleStatsOf(m: UiMount): ModuleUiStats | null {
    const raw = m.handle?.stats.ui as unknown;
    try {
      if (typeof raw === 'string' && raw) return JSON.parse(raw) as ModuleUiStats;
      if (raw && typeof raw === 'object') return raw as ModuleUiStats;
      return null;
    } catch {
      return null;
    }
  }

  hasDrawnFrame(panelId: string): boolean {
    const m = this.mounts.get(panelId);
    if (!m || !m.ready || !m.payload?.ui_piece) return false;
    const st = this.moduleStatsOf(m);
    return !!st && (st.frames ?? 0) >= 1;
  }

  /** Browser-side loading / first-frame progress for a UI panel, or null once drawn. */
  progressOf(panelId: string, nowMs: number): PanelProgress | null {
    const m = this.mounts.get(panelId);
    if (!m || !m.payload?.ui_piece) return null;
    if (this.stateOf(panelId)) return null;
    const elapsedS = m.startedAtMs > 0 ? Math.max(0, (nowMs - m.startedAtMs) / 1000) : null;
    if (m.starting || !m.handle || !m.ready) {
      return {
        active: true,
        error: false,
        stage: m.stage || 'script',
        label: m.stageLabel || 'Loading renderer',
        done: m.stageDone,
        total: m.stageTotal,
        elapsedS,
      };
    }
    const st = this.moduleStatsOf(m);
    if (st && (st.frames ?? 0) >= 1) return null;
    return {
      active: true,
      error: false,
      stage: 'first_frame',
      label: 'Waiting for first frame',
      elapsedS,
    };
  }

  /** A Canvas 2D fallback state to draw in place of the WASM canvas, or null while WASM draws. */
  stateOf(panelId: string): UiPanelState | null {
    const m = this.mounts.get(panelId);
    if (!m || !m.payload) return null;
    const piece = m.payload.ui_piece;
    if (!piece) return { kind: 'empty', label: 'No UI piece', detail: '' };
    if (piece.state === 'review') {
      return { kind: 'empty', label: 'UI piece in review', detail: 'Approve this piece in Caliper App to run it.' };
    }
    if (m.webgpuUnavailable) {
      return { kind: 'empty', label: 'WebGPU unavailable', detail: 'UI pieces require WebGPU in the browser.' };
    }
    if (m.failed) {
      return { kind: 'error', label: 'WebGPU unavailable', detail: m.failed };
    }
    return null;
  }

  /** Diagnostic snapshot of every mounted UI panel for browser tests. */
  debug(): Record<string, {
    mounted: boolean;
    failed: string;
    piece: { id: string; state: string; code: string } | null;
    pick: UiPiecePick | null;
    stats: ModuleUiStats | null;
  }> {
    const out: ReturnType<UiPieceViews['debug']> = {};
    for (const [id, m] of this.mounts) {
      const piece = m.payload?.ui_piece ?? null;
      const stats = this.moduleStatsOf(m);
      out[id] = {
        mounted: !!m.handle,
        failed: m.failed,
        piece: piece ? { id: piece.id, state: piece.state, code: piece.error?.code ?? stats?.code ?? '' } : null,
        pick: this.localPicks[id] ?? null,
        stats,
      };
    }
    return out;
  }

  /** The module canvas of a UI panel, for tests that inspect pixels or click widgets. */
  canvasOf(panelId: string): HTMLCanvasElement | null {
    return this.mounts.get(panelId)?.handle?.canvas ?? null;
  }
}
