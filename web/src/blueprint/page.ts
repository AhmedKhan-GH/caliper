// The browser viewer of instruments: the page that Caliper API serves at
// /v0/blueprint?token=<token>&instrument=<id>. It reads the token and the instrument's id
// from its own address, as the viewer page reads the stream's, asks the app
// for the saved blueprint (blueprint.get) and for each shown panel's data (panel.data),
// and draws them with the native runtime's layout and look. The app resolves
// every panel, transforms included; the page only draws. Every request goes
// out from the viewer origin, so the command layer runs reads only for it.
//
// Refresh: once a second the page asks for the blueprint again and, for each panel
// it shows, for its data with the version it has; the app answers "unchanged"
// without resolving until the panel's sources, the blueprint or the catalog change.
// A round draws once, after every answer, so that the colour key gives the
// lines their colours in the layout's order, as the app's first frame does.
//
// Programs: a scene panel's instances of pieces come with its panel.data and
// draw in the WebAssembly views over the panel's content (programs.ts); a
// pick there stays local to the page.
//
// Controls: a control leaf of the layout takes one control row, and the page
// shows each control with its state from panel.data, disabled, because every
// control changes the run or the app's values and the viewer origin only
// reads (controls.ts).

import {
  WebAudioPlayer,
  isBrowserAudioEnabled,
  type AudioAction,
  type AudioSourceMeta,
  type UiAudioInfo,
} from '../audio/player.js';
import {
  CONTROL_NOT_CLOSABLE,
  CONTROL_NOT_FOUND,
  INSTRUMENT_NOT_FOUND,
  LAYOUT_LOCKED,
  PANEL_NOT_CLOSABLE,
  PANEL_NOT_FOUND,
} from '../codes.gen.js';
import { PRODUCTS } from '../names.gen.js';
import { HTTP_API_PREFIX } from '../versions.gen.js';
import { computeLayout, effectiveLayout, findControl, findPanel, leafId, metricsForTextScale, panelTitle, type Rect, type BlueprintLayout, type TabChoice } from './layout.js';
import { drawControl, formatProgressStatus, progressElapsedSeconds, type ControlData } from './controls.js';
import { ProgramViews, type ProgramPick } from './programs.js';
import { UiPieceViews } from './ui_pieces.js';
import { COL, ColorKey } from './look.js';
import { drawCloseButton, drawPanel, drawProgressOverlay, drawState, drawTabs, type PanelProgress, type PanelView } from './draw.js';
import { preparePanel, type BoundTextLive, type PreparedPanel } from './prepare.js';
import type { CursorInfo, LayoutNode, PanelDataResult, ProgressPanelState, RunProgress, Blueprint, SceneData, UiPiecePayload } from './types.js';

export interface CommandEnvelope { ok: boolean; result?: any; error?: { code: string; message: string; where: string } }
export interface CloseResult { ok: boolean; error?: { code: string; message: string; where: string } }

/** Removes leaves in `closed` from a layout tree, collapsing single-child splits and empty tabs. */
function pruneClosed(node: LayoutNode | null, closed: Set<string>): LayoutNode | null {
  if (!node || closed.size === 0) return node;
  if (typeof node === 'string' || 'panel' in node) return closed.has(leafId(node)) ? null : node;
  if ('tabs' in node) {
    const kept = node.tabs.map((c) => pruneClosed(c, closed)).filter((c): c is LayoutNode => c !== null);
    return kept.length ? { ...node, tabs: kept } : null;
  }
  const kept = node.children.map((c) => pruneClosed(c, closed)).filter((c): c is LayoutNode => c !== null);
  if (!kept.length) return null;
  if (kept.length === 1) return kept[0];
  return {
    ...node,
    children: kept,
    ...(kept.length !== 2 ? { ratio: undefined } : {}),
    ...(node.shares && node.shares.length !== kept.length ? { shares: undefined } : {}),
  };
}

/**
 * The page's credentials: the viewer token of the read-only preview, which
 * also opens the views' files, or the browser session's token, which stays in
 * this page's memory, with its asset token for the files' addresses
 * (session.ts). main.ts fills them before start().
 */
export interface PageCredentials { token: string; assetToken: string; origin: 'viewer' | 'ui'; audio?: boolean }

/** POST /v0/commands/<name> with the page's token; the server takes the origin from the token. */
export async function command(base: URL, token: string, name: string, args: Record<string, unknown>,
                              origin: 'viewer' | 'ui' = 'viewer'): Promise<CommandEnvelope> {
  const res = await fetch(new URL(`/${HTTP_API_PREFIX}/commands/${name}`, base), {
    method: 'POST',
    headers: { 'Authorization': `Bearer ${token}`, 'Content-Type': 'application/json', 'X-Caliper-Origin': origin },
    body: JSON.stringify(args),
    cache: 'no-store',
  });
  if (res.status !== 200) {
    let message = `HTTP ${res.status}`;
    try {
      message = (await res.json()).error ?? message;
    } catch { /* not JSON */ }
    return { ok: false, error: { code: `http.${res.status}`, message, where: '' } };
  }
  return (await res.json()) as CommandEnvelope;
}

export interface PageParts {
  title: HTMLElement; area: HTMLElement; canvas: HTMLCanvasElement; status: HTMLElement; list: HTMLElement;
  /** Optional top canvas over WebGPU mounts for panel progress overlays. */
  overlay?: HTMLCanvasElement;
  /** The line under the bar that says why no live data shows (an instrument the app does not have open). */
  banner?: HTMLElement;
  /** The Lock Layout toggle in the page bar. */
  lock?: HTMLButtonElement;
}

/** What a refused page says: its link was used or expired, or its session ended (a reload ends it too). */
export const ENDED_DETAIL = 'This link or session has ended. Open the page again with Open in browser in Caliper App.';

/** What the page says when the app does not have the instrument open: no live source, value or kept step reaches it. */
export const NOT_OPEN_BANNER = 'The app does not have this instrument open. It shows data when the instrument is open in the app.';
export const NOT_OPEN_STATE = { label: 'Instrument not open in the app', detail: 'shows data when it is open in the app' };

interface PanelEntry { version: string; prepared: PreparedPanel | null; busy: boolean; view: PanelView; control: ControlData | null }

/** What a test reads of the page. */
export interface BlueprintPageState {
  status: string;
  /** The state the whole page shows in place of the instrument, or null. */
  state: string | null;
  /** The app does not have this instrument open (blueprint.get's open_in_app), and the banner that says so. */
  notOpen: boolean;
  banner: string;
  instrument: string;
  title: string;
  layoutLocked: boolean;
  panels: { id: string; title: string; primitive: string; drawn: boolean; state: string | null; info: string;
            progress: PanelProgress | null;
            closable: boolean; closeButton: { x: number; y: number; w: number; h: number } | null;
            rect: { x: number; y: number; w: number; h: number } }[];
  /** Hosted run progress, when reported by the app. */
  progress: RunProgress | null;
  /** The control leaves shown, with the state each shows. */
  controls: { id: string; kind: string; title: string; value: unknown; text: string; enabled: boolean; why: string;
              closable: boolean; rect: { x: number; y: number; w: number; h: number } }[];
  /** The series lines drawn, by panel: each line's name and colour. */
  lines: Record<string, { name: string; color: string }[]>;
  /** The scene panels' programs (programs.ts, ProgramViews.debug). */
  programs: ReturnType<ProgramViews['debug']>;
  /** The UI panels' pieces (ui_pieces.ts, UiPieceViews.debug). */
  uiPieces: ReturnType<UiPieceViews['debug']>;
  /** The page's own state, cursor, and picks, which never reach the app. */
  localState: Record<string, unknown>;
  localCursor: CursorInfo | null;
  audio: UiAudioInfo | null;
  picks: { panel: string; detail: ProgramPick }[];
  tabs: { path: string; labels: string[]; active: number }[];
  requests: number;
}

export class BlueprintPage {
  private blueprint: Blueprint | null = null;
  private blueprintText = '';
  private key: ColorKey | null = null;
  private layout: BlueprintLayout = { panels: [], tabs: [] };
  private readonly panels = new Map<string, PanelEntry>();
  private readonly tabs: TabChoice = {};
  private tabHits: { path: string; index: number; rect: { x: number; y: number; w: number; h: number } }[] = [];
  private closeHits: { id: string; rect: Rect }[] = [];
  private readonly closed = new Set<string>();
  private layoutLocked = false;
  private hoverPanel = '';
  private hoverClose = '';
  private status = 'connecting';
  private whole: { label: string; detail: string } | null = null;
  private requests = 0;
  private timer = 0;
  private animId = 0;
  private audioRafId = 0;
  private notOpen = false;
  private runProgress: RunProgress | null = null;
  private localCursor: CursorInfo | null = null;
  private lastIncomingCursor: CursorInfo | null = null;
  private lastSeenLatest: number | null = null;
  private audioPlayer: WebAudioPlayer | null = null;
  private readonly panelAudioSources = new Map<string, Record<string, AudioSourceMeta>>();
  private readonly lastPanelProgress = new Map<string, PanelProgress>();
  private readonly startedAtMs = performance.now();
  readonly programs: ProgramViews;
  readonly uiPieces: UiPieceViews;

  constructor(private readonly parts: PageParts, private readonly base: URL, private readonly credentials: PageCredentials,
              private readonly instrument: string, private readonly period = 1000) {
    this.programs = new ProgramViews(parts.area, base, () => credentials.assetToken, () => {
      this.uiPieces.syncStates();
      this.redraw();
    });
    this.uiPieces = new UiPieceViews(
      parts.area,
      base,
      () => credentials.assetToken,
      this.programs.localState,
      () => {
        this.syncProgramParams();
        this.redraw();
      },
      () => this.redraw(),
      this.programs.localPicks,
      (cursor) => {
        this.localCursor = { ...cursor, steps: Array.isArray(cursor.steps) ? [...cursor.steps] : [] };
        const effectiveStep = cursor.live && cursor.has_history ? cursor.latest : cursor.step;
        this.programs.setCursor(effectiveStep, cursor.live);
        this.audioPlayer?.setStep(effectiveStep);
        for (const { id } of this.layout.panels) {
          const entry = this.entry(id);
          if (!cursor.live && entry.prepared?.shownStep != null && entry.prepared.shownStep > cursor.step) {
            entry.prepared = null;
            entry.version = '';
          }
          void this.fetchPanel(id);
        }
        this.redraw();
      },
      (panelId, actionsJson) => this.handleUiAudio(panelId, actionsJson),
    );
    this.setAudioEnabled(credentials.audio === true);
    new ResizeObserver(() => this.redraw()).observe(parts.area);
    parts.canvas.addEventListener('click', (e) => this.onClick(e));
    parts.canvas.addEventListener('mousemove', (e) => this.onMove(e));
    parts.canvas.addEventListener('mouseleave', () => this.onLeave());
    parts.canvas.addEventListener('wheel', (e) => this.onWheel(e), { passive: false });
    parts.lock?.addEventListener('click', () => this.setLayoutLocked(!this.layoutLocked));
  }

  /** Re-pushes localState-bound params to all mounted scene and UI-embedded program instances. */
  private syncProgramParams(): void {
    const blueprint = this.blueprint;
    if (!blueprint) return;
    for (const panel of blueprint.panel ?? []) {
      if (panel.primitive === 'scene') {
        const programs = this.panels.get(panel.id)?.prepared?.programs;
        if (programs?.length) this.programs.update(panel, programs);
      } else if (panel.primitive === 'ui') {
        const uiPayload = this.panels.get(panel.id)?.prepared?.uiPiece;
        if (uiPayload?.programs?.length) this.uiPieces.update(panel, uiPayload);
      }
    }
  }

  /** Locks or unlocks the whole layout in this viewer. */
  setLayoutLocked(locked: boolean): void {
    this.layoutLocked = Boolean(locked);
    if (this.layoutLocked) this.hoverClose = '';
    this.syncLockButton();
    this.draw();
  }

  /** Closes a panel locally when it is closable and the layout is unlocked, or refuses with an error code. */
  closePanel(id: string): CloseResult {
    const panel = this.blueprint ? findPanel(this.blueprint, id) : undefined;
    if (!panel || this.closed.has(id)) {
      return { ok: false, error: { code: PANEL_NOT_FOUND, message: `The blueprint has no panel ${id}.`, where: 'args.id' } };
    }
    if (this.layoutLocked) {
      return { ok: false, error: { code: LAYOUT_LOCKED, message: "The instrument's layout is locked; unlock Lock Layout first.", where: 'instrument.layout_locked' } };
    }
    if (panel.closable === false) {
      return { ok: false, error: { code: PANEL_NOT_CLOSABLE, message: `The panel ${id} is not closable.`, where: 'args.id' } };
    }
    this.closed.add(id);
    if (this.hoverPanel === id) this.hoverPanel = '';
    if (this.hoverClose === id) this.hoverClose = '';
    this.redraw();
    return { ok: true };
  }

  /** Closes a control locally when it is closable and the layout is unlocked, or refuses with an error code. */
  closeControl(id: string): CloseResult {
    const control = this.blueprint ? findControl(this.blueprint, id) : undefined;
    if (!control || this.closed.has(id)) {
      return { ok: false, error: { code: CONTROL_NOT_FOUND, message: `The blueprint has no control ${id}.`, where: 'args.id' } };
    }
    if (this.layoutLocked) {
      return { ok: false, error: { code: LAYOUT_LOCKED, message: "The instrument's layout is locked; unlock Lock Layout first.", where: 'instrument.layout_locked' } };
    }
    if (control.closable === false) {
      return { ok: false, error: { code: CONTROL_NOT_CLOSABLE, message: `The control ${id} is not closable.`, where: 'args.id' } };
    }
    this.closed.add(id);
    this.redraw();
    return { ok: true };
  }

  private syncLockButton(): void {
    const btn = this.parts.lock;
    if (!btn) return;
    btn.hidden = !this.blueprint;
    btn.setAttribute('aria-pressed', this.layoutLocked ? 'true' : 'false');
    btn.title = this.layoutLocked ? 'Layout is locked — click to unlock' : 'Lock layout and prevent closing components';
  }

  private isRunProgressActive(): boolean {
    const st = this.runProgress?.state ?? '';
    return !!st && st !== 'ready' && st !== 'idle' && st !== 'error';
  }

  /** Active WebAudio player when both ?audio=1 and host session audio === true hold, else null. */
  get audio(): WebAudioPlayer | null {
    return this.audioPlayer;
  }

  /** Enables or disables browser audio playback based on the dual off-by-default gate. */
  setAudioEnabled(sessionAudio: boolean): void {
    const search = typeof window !== 'undefined' && window.location.search ? window.location.search : this.base.search;
    const active = isBrowserAudioEnabled(search, sessionAudio);
    this.uiPieces.setAudioEnabled(active);
    if (!active) {
      this.stopAudioPump();
      if (this.audioPlayer) {
        void this.audioPlayer.dispose();
        this.audioPlayer = null;
      }
      this.panelAudioSources.clear();
      return;
    }
    if (!this.audioPlayer) {
      this.audioPlayer = new WebAudioPlayer({
        base: this.base,
        token: () => this.credentials.token,
        apiPrefix: HTTP_API_PREFIX,
        sessionAudio: true,
        search,
        onChange: () => {
          this.pushAudioInfoToUi();
          this.syncAudioPump();
        },
        onError: (err, source) => {
          console.warn('[caliper-audio]', source ? `${source}:` : '', err.message);
        },
      });
    } else {
      this.audioPlayer.setSessionAudio(true);
    }
    this.pushAudioInfoToUi();
    this.syncAudioPump();
  }

  private pushAudioInfoToUi(): void {
    if (!this.audioPlayer?.enabled) return;
    this.uiPieces.feedUiAudio(JSON.stringify(this.audioPlayer.uiAudioInfo()));
  }

  private syncAudioPump(): void {
    if (this.audioPlayer?.playing()) {
      if (!this.audioRafId) {
        const tick = () => {
          this.audioRafId = 0;
          if (!this.audioPlayer?.playing()) {
            this.pushAudioInfoToUi();
            return;
          }
          this.pushAudioInfoToUi();
          this.audioRafId = requestAnimationFrame(tick);
        };
        this.audioRafId = requestAnimationFrame(tick);
      }
    } else {
      this.stopAudioPump();
    }
  }

  private stopAudioPump(): void {
    if (this.audioRafId) {
      cancelAnimationFrame(this.audioRafId);
      this.audioRafId = 0;
    }
  }

  private handleUiAudio(_panelId: string, actionsJson: string): void {
    if (!this.audioPlayer?.enabled) return;
    let parsed: unknown;
    try {
      parsed = JSON.parse(actionsJson);
    } catch {
      return;
    }
    if (!Array.isArray(parsed) || parsed.length === 0) return;
    const actions: AudioAction[] = [];
    let hasPlay = false;
    for (const item of parsed) {
      if (!item || typeof item !== 'object') continue;
      const obj = item as { kind?: unknown; source?: unknown; seconds?: unknown };
      if (obj.kind !== 'play' && obj.kind !== 'pause' && obj.kind !== 'seek') continue;
      if (obj.kind === 'play') hasPlay = true;
      actions.push({
        kind: obj.kind,
        ...(typeof obj.source === 'string' && obj.source.length > 0 ? { source: obj.source } : {}),
        ...(typeof obj.seconds === 'number' && Number.isFinite(obj.seconds) ? { seconds: obj.seconds } : {}),
      });
    }
    if (actions.length === 0) return;

    if (hasPlay) {
      const cur = this.localCursor ?? this.lastIncomingCursor;
      if (cur && (cur.live || cur.playing)) {
        const pinnedStep = cur.live && cur.has_history ? cur.latest : cur.step;
        this.localCursor = {
          ...cur,
          step: pinnedStep,
          live: false,
          playing: false,
          steps: Array.isArray(cur.steps) ? [...cur.steps] : [],
        };
        this.programs.setCursor(pinnedStep, false);
        this.uiPieces.pinCursor(pinnedStep);
      }
    }

    this.audioPlayer.applyActions(actions);
    this.pushAudioInfoToUi();
    this.syncAudioPump();
    this.redraw();
  }

  private syncPanelAudioSources(panelId: string, rawUi: UiPiecePayload | null): void {
    if (!this.audioPlayer?.enabled) return;
    const rawSources = rawUi?.audio_sources;
    if (rawSources && typeof rawSources === 'object' && Object.keys(rawSources).length > 0) {
      const normalized: Record<string, AudioSourceMeta> = {};
      const fallbackStep = typeof rawUi?.step === 'number' && Number.isFinite(rawUi.step)
        ? Math.trunc(rawUi.step)
        : (this.localCursor ? (this.localCursor.live ? this.localCursor.latest : this.localCursor.step) : null);
      for (const [slot, meta] of Object.entries(rawSources)) {
        if (!meta || typeof meta !== 'object') continue;
        const step = typeof meta.step === 'number' && Number.isFinite(meta.step) ? meta.step : (fallbackStep ?? 0);
        normalized[slot] = { ...meta, slot: meta.slot || slot, step };
      }
      this.panelAudioSources.set(panelId, normalized);
    } else {
      this.panelAudioSources.delete(panelId);
    }
    this.syncMergedAudioSources();
  }

  private syncMergedAudioSources(): void {
    if (!this.audioPlayer?.enabled) return;
    const merged: Record<string, AudioSourceMeta> = {};
    for (const sources of this.panelAudioSources.values()) {
      for (const [slot, meta] of Object.entries(sources)) {
        merged[slot] = meta;
      }
    }
    void this.audioPlayer.syncSources(merged);
  }

  start(): void {
    this.setAudioEnabled(this.credentials.audio === true);
    if (!this.instrument) {
      void this.listInstruments();
      return;
    }
    this.draw();
    const loop = async () => {
      await this.refresh();
      const delay = this.isRunProgressActive() ? Math.min(this.period, 250) : this.period;
      this.timer = window.setTimeout(loop, delay);
    };
    void loop();
  }

  stop(): void {
    window.clearTimeout(this.timer);
    if (this.animId) {
      cancelAnimationFrame(this.animId);
      this.animId = 0;
    }
    this.stopAudioPump();
    if (this.audioPlayer) {
      void this.audioPlayer.dispose();
      this.audioPlayer = null;
    }
    this.panelAudioSources.clear();
  }

  /** Without an instrument in the address, the page lists the workspace's saved instruments as links. */
  private async listInstruments(): Promise<void> {
    this.parts.title.textContent = 'Instruments';
    this.parts.canvas.hidden = true;
    let env: CommandEnvelope;
    try {
      env = await command(this.base, this.credentials.token, 'instrument.list', {}, this.credentials.origin);
    } catch {
      this.setStatus('offline');
      return;
    }
    this.setStatus(env.ok ? 'connected' : env.error?.code ?? 'error');
    const list = this.parts.list;
    list.hidden = false;
    list.replaceChildren();
    for (const a of env.ok ? (env.result.instruments as { id: string; title: string }[]) : []) {
      const li = document.createElement('li');
      const link = document.createElement('a');
      const url = new URL(location.href);
      url.searchParams.set('instrument', a.id);
      link.href = url.toString();
      link.textContent = a.title;
      const id = document.createElement('span');
      id.textContent = a.id;
      li.append(link, id);
      list.append(li);
    }
  }

  private setStatus(s: string): void {
    if (s === this.status) return;
    this.status = s;
    this.redraw();
  }

  /** One round: the blueprint, then the data of every panel shown whose version may have moved. */
  async refresh(): Promise<void> {
    let env: CommandEnvelope;
    try {
      this.requests++;
      env = await command(this.base, this.credentials.token, 'blueprint.get', { instrument: this.instrument }, this.credentials.origin);
    } catch {
      this.setStatus('offline');
      return;
    }
    if (!env.ok) {
      const code = env.error?.code ?? '';
      const label = code === INSTRUMENT_NOT_FOUND ? 'Missing instrument'
        : code === 'http.401' || code === 'http.403' ? 'Access refused' : code === 'http.404' ? 'No command layer' : 'No blueprint';
      this.whole = { label, detail: code === INSTRUMENT_NOT_FOUND ? this.instrument : code === 'http.401' ? ENDED_DETAIL : code };
      this.blueprint = null;
      this.blueprintText = '';
      this.layoutLocked = false;
      this.closed.clear();
      this.syncLockButton();
      this.setStatus('connected');
      this.redraw();
      return;
    }
    this.whole = null;
    if (env.result.progress && typeof env.result.progress === 'object') {
      this.runProgress = env.result.progress as RunProgress;
    } else if (env.result.open_in_app === false) {
      this.runProgress = null;
    }
    // A saved instrument that the app does not have open gets no live data: the page says so, and asks
    // for every panel again when that changes.
    const notOpen = env.result.open_in_app === false;
    if (notOpen !== this.notOpen) {
      this.notOpen = notOpen;
      for (const e of this.panels.values()) e.version = '';
      const b = this.parts.banner;
      if (b) {
        b.textContent = notOpen ? NOT_OPEN_BANNER : '';
        b.hidden = !notOpen;
      }
    }
    if (env.result.text !== this.blueprintText) {
      this.blueprintText = env.result.text;
      this.blueprint = env.result.json as Blueprint;
      this.layoutLocked = Boolean(this.blueprint.instrument?.layout_locked);
      this.closed.clear();
      this.hoverPanel = '';
      this.hoverClose = '';
      this.syncLockButton();
      this.key = new ColorKey(this.blueprint);
      this.localCursor = null;
      this.lastIncomingCursor = null;
      this.lastSeenLatest = null;
      this.programs.clearCursor();
      this.uiPieces.clearCursor();
      this.programs.setBlueprint(this.blueprint);
      this.uiPieces.setBlueprint(this.blueprint);
      for (const id of [...this.panels.keys()]) if (!findPanel(this.blueprint, id) && !findControl(this.blueprint, id)) this.panels.delete(id);
      for (const id of [...this.panelAudioSources.keys()]) {
        if (!findPanel(this.blueprint, id)) this.panelAudioSources.delete(id);
      }
      this.syncMergedAudioSources();
      const t = this.blueprint.instrument?.title || this.instrument;
      this.parts.title.textContent = t;
      document.title = `${t} · ${PRODUCTS.web.title}`;
    }
    this.setStatus('connected');
    this.uiPieces.setRunState(this.runProgress?.state ?? '');
    this.draw();   // the layout of this blueprint, whose leaves the round fetches
    await Promise.all(this.layout.panels.map((lp) => this.fetchPanel(lp.id, false)));
    this.uiPieces.syncStates();
    this.redraw();
  }

  private entry(id: string): PanelEntry {
    let e = this.panels.get(id);
    if (!e) {
      e = { version: '', prepared: null, busy: false, view: { scroll: 0 }, control: null };
      this.panels.set(id, e);
    }
    return e;
  }

  /** Applies incoming server cursor_info: detects run restarts and advances live viewers after cursor.follow(). */
  private applyIncomingCursor(incoming: CursorInfo | undefined): void {
    if (!incoming) return;
    const incomingSteps = Array.isArray(incoming.steps) ? [...incoming.steps] : [];
    const hasHistory = Boolean(incoming.has_history || incomingSteps.length > 0);
    const latest = typeof incoming.latest === 'number' && Number.isFinite(incoming.latest) ? incoming.latest : null;
    this.lastIncomingCursor = { ...incoming, has_history: hasHistory, steps: incomingSteps };
    if (this.lastSeenLatest !== null && (!hasHistory || (latest !== null && latest < this.lastSeenLatest))) {
      // Run restarted or forked to an earlier latest step: clear page-local cursor and cached resource rings.
      this.localCursor = null;
      this.lastSeenLatest = null;
      this.audioPlayer?.setStep(null);
      this.uiPieces.clearCursor();
      this.uiPieces.clearResources();
      this.programs.clearCursor();
      this.programs.clearResources();
    }
    if (hasHistory && latest !== null) {
      this.lastSeenLatest = latest;
    }
    const liveStep = hasHistory && latest !== null ? latest : incoming.step;
    if (!this.localCursor) {
      const targetStep = incoming.live ? liveStep : incoming.step;
      this.programs.setCursor(targetStep, incoming.live);
      this.uiPieces.setCursor(targetStep, incoming.live);
      this.audioPlayer?.setStep(targetStep);
      return;
    }
    if (this.localCursor.live && !this.localCursor.playing) {
      this.programs.setCursor(liveStep, true);
      this.uiPieces.setCursor(liveStep, true);
      this.audioPlayer?.setStep(liveStep);
      this.localCursor = {
        ...incoming,
        step: liveStep,
        live: true,
        playing: false,
        speed: this.localCursor.speed,
        has_history: hasHistory,
        steps: incomingSteps,
      };
      return;
    }
    const previousStep = this.localCursor.step;
    const first = Number.isFinite(incoming.first) ? incoming.first : (incomingSteps[0] ?? previousStep);
    const step = hasHistory ? Math.max(first, previousStep) : previousStep;
    this.localCursor = {
      ...this.localCursor,
      step,
      first,
      latest: latest ?? this.localCursor.latest,
      has_history: hasHistory,
      steps: incomingSteps,
    };
    if (step !== previousStep) {
      this.programs.setCursor(step, false);
      this.uiPieces.clampHeldCursor(first);
      this.uiPieces.setCursor(step, false);
      this.audioPlayer?.setStep(step);
    }
  }

  /** The data of one leaf, a panel or a control; `redraw` false when the caller draws after a round. */
  private async fetchPanel(id: string, redraw = true): Promise<void> {
    const blueprint = this.blueprint;
    if (!blueprint) return;
    const panel = findPanel(blueprint, id);
    const control = panel ? undefined : findControl(blueprint, id);
    if (!panel && !control) return;
    const e = this.entry(id);
    if (e.busy) return;
    const requestedStep = () => this.localCursor ? (this.localCursor.live ? null : this.localCursor.step) : undefined;
    const cursorStep = requestedStep();
    e.busy = true;
    try {
      this.requests++;
      const env = await command(this.base, this.credentials.token, 'panel.data',
        { instrument: this.instrument, panel: id, known: e.version, cursor_step: cursorStep }, this.credentials.origin);
      if (this.blueprint !== blueprint || requestedStep() !== cursorStep) return;
      if (control) {
        if (env.ok && !env.result.unchanged && env.result.data) {
          e.control = env.result.data as ControlData;
          e.version = env.result.version;
          if (e.control.progress && typeof e.control.progress === 'object') {
            this.runProgress = e.control.progress;
          } else if ((e.control.bind === 'param:output.status' || e.control.id === 'trace_status') && e.control.progress === null) {
            this.runProgress = null;
          }
        } else if (!env.ok) {
          e.control = null;
          e.version = '';
        }
      } else if (!env.ok) {
        e.prepared = preparePanel(blueprint, panel!, { panel: id, primitive: panel!.primitive, version: '', unchanged: false,
          error: env.error!, state: null, bounds: [], data: null });
        e.version = '';
      } else {
        const r = env.result as PanelDataResult;
        if (!r.unchanged) {
          this.applyIncomingCursor((r.data as SceneData | UiPiecePayload | null)?.cursor_info);
          if (requestedStep() !== cursorStep) return;
          if (cursorStep != null && panel!.primitive !== 'ui' && r.source_gate?.step != null && r.source_gate.step > cursorStep) {
            e.prepared = null;
            e.version = '';
            this.redraw();
            return;
          }
          e.prepared = preparePanel(blueprint, panel!, r, e.prepared);
          // An offline source of an instrument that the app does not have open: say that, not "Source offline".
          if (this.notOpen && e.prepared.state?.label === 'Source offline') e.prepared.state = { ...NOT_OPEN_STATE };
          e.version = r.version;
          if (e.prepared.programs) {
            this.programs.update(panel!, e.prepared.programs);
          }
          if (e.prepared.uiPiece) {
            const rawUi = r.data as UiPiecePayload | null;
            const uiPayload: UiPiecePayload = {
              ...e.prepared.uiPiece,
              raw_sources: rawUi?.raw_sources ?? {},
              tensors: rawUi?.tensors && typeof rawUi.tensors === 'object' ? rawUi.tensors : {},
              tables: rawUi?.tables && typeof rawUi.tables === 'object' ? rawUi.tables : {},
              ...(rawUi?.cursor_info ? { cursor_info: rawUi.cursor_info } : {}),
              ...(Array.isArray(rawUi?.programs) ? { programs: rawUi.programs } : {}),
            };
            if (typeof rawUi?.run_state === 'string') uiPayload.run_state = rawUi.run_state;
            else delete uiPayload.run_state;
            e.prepared.uiPiece = uiPayload;
            this.uiPieces.update(panel!, uiPayload);
            if (this.audioPlayer?.enabled) {
              this.syncPanelAudioSources(panel!.id, rawUi);
            }
          }
        }
      }
    } catch {
      this.setStatus('offline');
    } finally {
      e.busy = false;
      if (this.blueprint === blueprint && requestedStep() !== cursorStep) void this.fetchPanel(id);
    }
    if (redraw) this.redraw();
  }

  private redrawQueued = false;

  redraw(): void {
    if (this.redrawQueued) return;
    this.redrawQueued = true;
    requestAnimationFrame(() => {
      this.redrawQueued = false;
      this.draw();
    });
  }

  private isPlaceholderPanel(p: PreparedPanel | null): boolean {
    if (!p || p.state) return true;
    if (p.primitive === 'text' && p.text && !p.text.hasValue && !p.text.bound) {
      const t = p.text.text;
      return !t || t === 'The trace is not available.' || t === 'No feature is selected.';
    }
    return false;
  }

  private panelProgressFromRun(obj: ProgressPanelState | RunProgress, elapsedS: number | null, translucent: boolean): PanelProgress | null {
    const state = obj.state || '';
    if (!state || state === 'ready' || state === 'idle') return null;
    const isErr = state === 'error';
    return {
      active: true,
      error: isErr,
      stage: obj.stage || state,
      label: obj.label || (isErr ? 'Error' : state),
      detail: isErr ? (obj.error ?? undefined) : undefined,
      done: typeof obj.done === 'number' ? obj.done : null,
      total: typeof obj.total === 'number' ? obj.total : null,
      elapsedS,
      translucent,
    };
  }

  private resolvePanelProgress(panelId: string, primitive: string, e: PanelEntry, nowMs: number): PanelProgress | null {
    if (this.notOpen) return null;
    const rp = this.runProgress;
    const runState = rp?.state ?? '';
    const runActive = !!runState && runState !== 'ready' && runState !== 'idle';
    const elapsedS = progressElapsedSeconds(rp);
    const hasScenePrograms = primitive === 'scene' && this.programs.has(panelId);
    const sceneWaiting = hasScenePrograms && !this.programs.hasDrawnFrame(panelId);
    const hasUiPiece = primitive === 'ui' && this.uiPieces.has(panelId);
    const uiWaiting = hasUiPiece && !this.uiPieces.hasDrawnFrame(panelId);
    const emptyOrPlaceholder = this.isPlaceholderPanel(e.prepared) || sceneWaiting || uiWaiting;

    if (rp?.panels && rp.panels[panelId]) {
      const p = this.panelProgressFromRun(rp.panels[panelId], elapsedS, !emptyOrPlaceholder);
      if (p) return p;
    } else if (rp && runActive && (emptyOrPlaceholder || runState === 'starting' || runState === 'loading')) {
      const p = this.panelProgressFromRun(rp, elapsedS, !emptyOrPlaceholder);
      if (p) return p;
    }
    if (hasScenePrograms) {
      const bp = this.programs.progressOf(panelId, nowMs);
      if (bp) return bp;
    }
    if (hasUiPiece) {
      const up = this.uiPieces.progressOf(panelId, nowMs);
      if (up) return up;
    }
    if (!e.prepared && e.busy) {
      return {
        active: true,
        error: false,
        stage: 'loading',
        label: 'Loading panel data',
        elapsedS: Math.max(0, (nowMs - this.startedAtMs) / 1000),
      };
    }
    return null;
  }

  private draw(): void {
    const { canvas, overlay, area, status } = this.parts;
    const nowMs = performance.now();
    const w = Math.max(1, Math.floor(area.clientWidth)), h = Math.max(1, Math.floor(area.clientHeight));
    const dpr = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      canvas.style.width = `${w}px`;
      canvas.style.height = `${h}px`;
    }
    const ctx = canvas.getContext('2d')!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    let octx: CanvasRenderingContext2D | null = null;
    if (overlay) {
      if (overlay.width !== Math.round(w * dpr) || overlay.height !== Math.round(h * dpr)) {
        overlay.width = Math.round(w * dpr);
        overlay.height = Math.round(h * dpr);
        overlay.style.width = `${w}px`;
        overlay.style.height = `${h}px`;
      }
      octx = overlay.getContext('2d');
      if (octx) {
        octx.setTransform(dpr, 0, 0, dpr, 0, 0);
        octx.clearRect(0, 0, w, h);
      }
    }
    // The rules between the panels: the area in the rule colour, which the
    // panels leave showing in the gaps of the layout.
    ctx.fillStyle = COL.rule;
    ctx.fillRect(0, 0, w, h);
    const blueprint = this.blueprint;
    const root = blueprint ? pruneClosed(effectiveLayout(blueprint), this.closed) : null;
    const before = this.layout.panels.map((p) => p.id).join(' ');
    this.layout = blueprint && root ? computeLayout(root, blueprint, { x: 0, y: 0, w, h }, metricsForTextScale(1), this.tabs) : { panels: [], tabs: [] };
    this.closeHits = [];
    this.lastPanelProgress.clear();
    let needsAnim = this.isRunProgressActive();
    if (!blueprint || !root) {
      this.programs.hideAll(new Set());
      this.uiPieces.hideAll(new Set());
      ctx.fillStyle = COL.ground;
      ctx.fillRect(0, 0, w, h);
      if (!this.whole && !blueprint && this.status === 'connecting') {
        drawProgressOverlay(ctx, {
          active: true,
          error: false,
          stage: 'connecting',
          label: `Connecting to ${PRODUCTS.app.title}`,
          elapsedS: Math.max(0, (nowMs - this.startedAtMs) / 1000),
        }, { x: 0, y: 0, w, h }, nowMs);
        needsAnim = true;
      } else {
        const st = this.whole ?? (blueprint ? { label: 'No panels', detail: blueprint.instrument?.title || this.instrument } : { label: this.status === 'offline' ? 'Offline' : 'Connecting', detail: this.instrument });
        drawState(ctx, st, { x: 0, y: 0, w, h });
      }
    } else {
      this.tabHits = [];
      for (const t of this.layout.tabs) {
        const shown = t.path ? `${t.path}.${t.active}` : String(t.active);
        const lp = this.layout.panels.find((p) => p.path === shown && p.tab);
        const e = lp ? this.panels.get(lp.id) : undefined;
        const info = e?.prepared && !e.prepared.state ? e.prepared.info : '';
        drawTabs(ctx, t, info).forEach((rect, index) => this.tabHits.push({ path: t.path, index, rect }));
      }
      const live: BoundTextLive = {
        localState: this.programs.localState,
        localPicks: this.uiPieces.localPicks,
        programPicks: this.programs.localPicks,
      };
      for (const lp of this.layout.panels) {
        if (lp.rect.w < 1 || lp.rect.h < 1) continue;
        const e = this.entry(lp.id);
        if (lp.control) {
          const c = findControl(blueprint, lp.id)!;
          drawControl(ctx, e.control, c.title ?? c.id, c.kind, lp.rect, this.runProgress);
          continue;
        }
        const panel = findPanel(blueprint, lp.id);
        if (!panel) continue;
        const prog = this.resolvePanelProgress(panel.id, panel.primitive, e, nowMs);
        if (prog) {
          this.lastPanelProgress.set(panel.id, prog);
          if (!prog.error) needsAnim = true;
        }
        const frame = drawPanel(ctx, e.prepared, panelTitle(blueprint, panel), lp.rect, !lp.tab, this.key!, e.view, prog, nowMs, live);
        if (panel.primitive === 'scene' && this.programs.has(panel.id)) {
          const st = this.notOpen ? NOT_OPEN_STATE : this.programs.stateOf(panel.id);
          if (st) {
            drawState(ctx, st, frame.content);
            this.programs.place(panel.id, null);
          } else {
            this.programs.place(panel.id, frame.content);
            if (prog) {
              drawProgressOverlay(octx ?? ctx, prog, frame.content, nowMs);
            }
          }
        } else if (panel.primitive === 'scene' && prog) {
          drawProgressOverlay(octx ?? ctx, prog, frame.content, nowMs);
        } else if (panel.primitive === 'ui') {
          const st = this.notOpen ? NOT_OPEN_STATE : this.uiPieces.stateOf(panel.id);
          if (st) {
            if (!e.prepared?.state) drawState(ctx, st, frame.content);
            this.uiPieces.place(panel.id, null);
          } else if (this.uiPieces.has(panel.id)) {
            this.uiPieces.place(panel.id, frame.content);
            if (prog) {
              drawProgressOverlay(octx ?? ctx, prog, frame.content, nowMs);
            }
          } else if (prog) {
            drawProgressOverlay(octx ?? ctx, prog, frame.content, nowMs);
          }
        }
        if (!this.layoutLocked && panel.closable !== false) {
          const side = frame.header.h >= 1 ? frame.header.h : 22;
          const rect: Rect = frame.header.h >= 1
            ? { x: frame.header.x + frame.header.w - side, y: frame.header.y, w: side, h: side }
            : { x: lp.rect.x + lp.rect.w - side, y: lp.rect.y, w: side, h: side };
          this.closeHits.push({ id: lp.id, rect });
          if (this.hoverPanel === lp.id || this.hoverClose === lp.id) {
            const targetCtx = frame.header.h < 1 && octx ? octx : ctx;
            drawCloseButton(targetCtx, rect, this.hoverClose === lp.id);
          }
        }
      }
      const visible = new Set(this.layout.panels.map((p) => p.id));
      this.programs.hideAll(visible);
      this.uiPieces.hideAll(visible);
      // A panel that a tab has just shown is fetched at once.
      if (this.layout.panels.map((p) => p.id).join(' ') !== before)
        for (const lp of this.layout.panels) {
          const e = this.panels.get(lp.id);
          if (!e?.prepared && !e?.control) void this.fetchPanel(lp.id);
        }
    }
    const nPanels = blueprint ? (blueprint.panel ?? []).filter((p) => !this.closed.has(p.id)).length : 0;
    const nSources = blueprint?.source?.length ?? 0;
    const liveStatus = this.notOpen ? '' : formatProgressStatus(this.runProgress);
    const items = [this.status, ...(blueprint ? [`instrument ${this.instrument}`, `${nPanels} panel${nPanels === 1 ? '' : 's'}`,
      `${nSources} source${nSources === 1 ? '' : 's'}`, ...(this.layoutLocked ? ['layout locked'] : [])] : []),
      ...(liveStatus ? [liveStatus] : [])];
    const text = items.join('  ·  ');
    if (status.textContent !== text) status.textContent = text;
    status.dataset.state = this.status;
    if (needsAnim && !this.animId) {
      this.animId = requestAnimationFrame(() => {
        this.animId = 0;
        this.draw();
      });
    }
  }

  private onClick(e: MouseEvent): void {
    const r = this.parts.canvas.getBoundingClientRect();
    const x = e.clientX - r.left, y = e.clientY - r.top;
    for (const h of this.closeHits) {
      if (x >= h.rect.x && x < h.rect.x + h.rect.w && y >= h.rect.y && y < h.rect.y + h.rect.h) {
        this.closePanel(h.id);
        return;
      }
    }
    for (const h of this.tabHits) {
      if (x >= h.rect.x && x < h.rect.x + h.rect.w && y >= h.rect.y && y < h.rect.y + h.rect.h) {
        this.tabs[h.path] = h.index;
        this.redraw();
        return;
      }
    }
  }

  private onLeave(): void {
    if (!this.hoverPanel && !this.hoverClose) return;
    this.hoverPanel = '';
    this.hoverClose = '';
    this.parts.canvas.style.cursor = '';
    this.redraw();
  }

  /** Hover tracks a closable panel's × control and shows why a control is disabled. */
  private onMove(e: MouseEvent): void {
    const r = this.parts.canvas.getBoundingClientRect();
    const x = e.clientX - r.left, y = e.clientY - r.top;
    let tip = '';
    let nextPanel = '';
    let nextClose = '';
    for (const h of this.closeHits) {
      if (x >= h.rect.x && x < h.rect.x + h.rect.w && y >= h.rect.y && y < h.rect.y + h.rect.h) {
        nextClose = h.id;
        tip = 'Remove panel';
        break;
      }
    }
    for (const lp of this.layout.panels) {
      const q = lp.rect;
      if (x < q.x || x >= q.x + q.w || y < q.y || y >= q.y + q.h) continue;
      if (lp.control) {
        const c = this.panels.get(lp.id)?.control;
        if (!tip && c && !c.enabled) tip = c.why;
      } else {
        nextPanel = lp.id;
      }
    }
    this.parts.canvas.style.cursor = nextClose ? 'pointer' : '';
    if (this.parts.canvas.title !== tip) this.parts.canvas.title = tip;
    if (nextPanel !== this.hoverPanel || nextClose !== this.hoverClose) {
      this.hoverPanel = nextPanel;
      this.hoverClose = nextClose;
      this.redraw();
    }
  }

  private onWheel(e: WheelEvent): void {
    const r = this.parts.canvas.getBoundingClientRect();
    const x = e.clientX - r.left, y = e.clientY - r.top;
    for (const lp of this.layout.panels) {
      const q = lp.rect;
      if (x < q.x || x >= q.x + q.w || y < q.y || y >= q.y + q.h) continue;
      const ent = this.panels.get(lp.id);
      if (ent?.prepared?.primitive !== 'table') return;
      e.preventDefault();
      ent.view.scroll = Math.max(0, ent.view.scroll + Math.sign(e.deltaY) * 3);
      this.redraw();
      return;
    }
  }

  debugState(): BlueprintPageState {
    const blueprint = this.blueprint;
    return {
      status: this.status,
      state: this.whole?.label ?? null,
      notOpen: this.notOpen,
      banner: this.parts.banner && !this.parts.banner.hidden ? this.parts.banner.textContent ?? '' : '',
      instrument: this.instrument,
      title: blueprint ? blueprint.instrument?.title || this.instrument : '',
      layoutLocked: this.layoutLocked,
      controls: this.layout.panels.filter((lp) => lp.control).map((lp) => {
        const c = this.panels.get(lp.id)?.control ?? null;
        const sc = blueprint ? findControl(blueprint, lp.id) : undefined;
        return { id: lp.id, kind: sc?.kind ?? '', title: sc?.title ?? lp.id, value: c?.value ?? null, text: c?.text ?? '',
          enabled: c?.enabled ?? false, why: c?.why ?? '', closable: !this.layoutLocked && sc?.closable !== false, rect: { ...lp.rect } };
      }),
      lines: Object.fromEntries(this.layout.panels.filter((lp) => this.panels.get(lp.id)?.prepared?.series).map((lp) => [lp.id,
        this.panels.get(lp.id)!.prepared!.series!.lines.map((l) => ({ name: l.name, color: this.key!.find(l.name) ?? '' }))])),
      panels: this.layout.panels.filter((lp) => !lp.control).map((lp) => {
        const e = this.panels.get(lp.id);
        const p = e?.prepared ?? null;
        const panel = blueprint ? findPanel(blueprint, lp.id) : undefined;
        // A scene or UI panel may show a state over it: the instrument not open, WebGPU unavailable, or review.
        const over = panel?.primitive === 'scene' && this.programs.has(lp.id)
          ? (this.notOpen ? NOT_OPEN_STATE : this.programs.stateOf(lp.id))
          : panel?.primitive === 'ui' && this.uiPieces.has(lp.id)
            ? (this.notOpen ? NOT_OPEN_STATE : this.uiPieces.stateOf(lp.id))
            : null;
        const hit = this.closeHits.find((h) => h.id === lp.id);
        return { id: lp.id, title: p?.title ?? (blueprint && panel ? panelTitle(blueprint, panel) : lp.id), primitive: panel?.primitive ?? '',
          drawn: !!p && !p.state && !over, state: over?.label ?? p?.state?.label ?? null, info: p?.info ?? '',
          progress: this.lastPanelProgress.get(lp.id) ?? null,
          closable: !this.layoutLocked && panel?.closable !== false, closeButton: hit ? { ...hit.rect } : null, rect: { ...lp.rect } };
      }),
      progress: this.runProgress,
      tabs: this.layout.tabs.map((t) => ({ path: t.path, labels: [...t.labels], active: t.active })),
      programs: this.programs.debug(),
      uiPieces: this.uiPieces.debug(),
      localState: { ...this.programs.localState },
      localCursor: this.localCursor ? { ...this.localCursor, steps: [...this.localCursor.steps] } : null,
      audio: this.audioPlayer?.enabled ? this.audioPlayer.uiAudioInfo() : null,
      picks: [...this.programs.picks],
      requests: this.requests,
    };
  }
}
