// The <caliper-view> element: one live view of a Caliper stream, with a header
// (name, data view picker, status dot) and a drawing area. Elements with the
// same src share one socket; the `source` property takes any StreamClient.
//
// What draws the area is decided per view once its kind is known, by decide()
// below, the one place that states the rule: Caliper's own views compiled to
// WebAssembly (wasm.ts), which are the page's only WebGPU drawing, or this
// element's TypeScript views, which draw with Canvas 2D; one page can mix
// both. The header is the element's in both cases: with
// the WebAssembly views the shared socket carries only the metadata (VIEWS,
// no subscription), the module streams the view on its own connection, the
// picker sends its choice through the module's setDataView, and the module's
// data view reply updates the picker. A selection, pick or hover in a
// WebAssembly view goes to the producer on the module's connection, with the
// same detail the TypeScript views send, and its selections come out of the
// element as caliper-select events just the same; the header line about the
// view comes from the facts the module reports.
//
// Wire protocol 3.1, on the shared socket: the header shows the run state
// whenever the producer has one, and with the attribute run-controls also
// Pause or Resume and Step (methods pause(), resume(), step(n)). With link, a
// selection carries its item space and items, and the producer's SELECTION is
// drawn in the view whose axis carries the space (event caliper-selection);
// with details, the selection's item details show under the view it was made
// in. docs/web/browser-elements.md has the whole interface.

import { acquire, release } from './client/socket.js';
import { ReplaySource } from './client/replay.js';
import type { StreamClient, StreamListener } from './client/stream.js';
import { PRODUCTS } from './names.gen.js';
import {
  CAP, KIND_IDS, kindName, LIMITS, type ControlReplyMsg, type DataView, type Kind, type SelectionMsg, type SeriesMsg,
  type SnapshotMsg, type ViewEntry,
} from './protocol/messages.js';
import type { LinkAxis, LiveView, ViewHost } from './views/base.js';
import { HeatmapView } from './views/heatmap.js';
import { HistogramView } from './views/histogram.js';
import { RunBar } from './controls/run.js';
import { toggle } from './views/base.js';
import { Picker } from './views/picker.js';
import { PointsView } from './views/points.js';
import { SeriesView } from './views/series.js';
import { hasAdapter, mountWasm, resolveWasmBase, wasmKinds, type WasmHandle } from './wasm.js';
import { factsInfo, type ViewFacts } from './views/info.js';
import { C, FONT_MONO, FONT_TEXT, fmt } from './views/theme.js';

const STYLE = `
:host { display: block; height: var(--caliper-view-height, 320px); min-width: 220px; color: ${C.parchment};
  font: 13px/1.4 ${FONT_TEXT}; -webkit-font-smoothing: antialiased; }
:host([hidden]) { display: none; }
* { box-sizing: border-box; }
.plate { height: 100%; display: flex; flex-direction: column; background: ${C.plate}; border: 1px solid ${C.ruleFaint};
  border-radius: 6px; overflow: hidden; }
.head { display: flex; align-items: center; flex-wrap: wrap; gap: 4px 10px; padding: 5px 10px; min-height: 33px;
  border-bottom: 1px solid ${C.ruleFaint}; }
.name { font-size: 13.5px; color: ${C.parchment}; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 18em; }
.picker { display: contents; }
.picker label { display: inline-flex; align-items: center; gap: 4px; color: ${C.faint}; font-size: 12px; }
select, input { font: 12px ${FONT_TEXT}; color: ${C.parchment}; background: ${C.deep}; border: 1px solid ${C.rule};
  border-radius: 3px; padding: 1px 3px; height: 21px; }
input { width: 5.5em; font-family: ${FONT_MONO}; }
select:focus-visible, input:focus-visible, button:focus-visible { outline: 1px solid ${C.bronze}; outline-offset: 1px; }
.info { margin-left: auto; color: ${C.faint}; font: 11px ${FONT_MONO}; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; min-width: 0; }
.tools { display: inline-flex; gap: 4px; }
.tool { font: 11px ${FONT_TEXT}; letter-spacing: .06em; color: ${C.faint}; background: transparent; border: 1px solid ${C.rule};
  border-radius: 3px; padding: 1px 7px; height: 21px; cursor: pointer; }
.tool:hover { color: ${C.parchment}; }
.tool[aria-pressed="true"] { color: ${C.bronze}; border-color: ${C.bronze}; }
.tool:disabled { opacity: .45; cursor: default; }
.tool:disabled:hover { color: ${C.faint}; }
.tool[hidden] { display: none; }
.retry:hover { border-color: ${C.bronze}; }
.reconnect { font: 11px ${FONT_MONO}; color: ${C.bronze}; white-space: nowrap; }
.reconnect[hidden] { display: none; }
.run { display: inline-flex; align-items: center; gap: 4px; }
.run[hidden], .run [hidden] { display: none; }
.badge { font: 11px ${FONT_MONO}; color: ${C.faint}; border: 1px solid ${C.rule}; border-radius: 3px; padding: 1px 6px; white-space: nowrap; }
.badge[data-state="paused"], .badge[data-state="pausing"] { color: ${C.bronze}; border-color: ${C.bronze}; }
.dot { width: 8px; height: 8px; border-radius: 50%; flex: none; border: 1px solid ${C.faint}; }
.dot[data-state="connected"] { background: ${C.bronze}; border-color: ${C.bronze}; }
.dot[data-state="reconnecting"] { border-color: ${C.bronze}; }
.dot[data-state="ended"] { background: ${C.rule}; border-color: ${C.rule}; }
.body { position: relative; flex: 1; min-height: 0; }
.body canvas { position: absolute; inset: 0; width: 100%; height: 100%; display: block; }
.body canvas.overlay { z-index: 1; cursor: crosshair; touch-action: none; }
.plate[hidden], .wasm[hidden], canvas.overlay[hidden] { display: none; }
.wasm { position: absolute; inset: 0; }
.wasm.is-pending { visibility: hidden; }
.tip { position: absolute; z-index: 2; pointer-events: none; background: rgba(24, 23, 21, .94); border: 1px solid ${C.rule};
  border-radius: 4px; padding: 4px 7px; font: 11.5px/1.45 ${FONT_MONO}; color: ${C.parchment}; white-space: pre; }
.msg { position: absolute; inset: 0; z-index: 2; display: flex; align-items: center; justify-content: center; padding: 16px;
  text-align: center; color: ${C.faint}; font-size: 13px; pointer-events: none; }
.msg.error { color: ${C.secondary}; align-items: flex-end; }
.msg.error span { background: rgba(24, 23, 21, .94); border: 1px solid ${C.rule}; border-radius: 4px; padding: 5px 9px; }
.details { flex: none; max-height: 7.6em; overflow: auto; border-top: 1px solid ${C.ruleFaint}; padding: 3px 10px 4px; font: 11.5px/1.45 ${FONT_MONO}; }
.details[hidden] { display: none; }
.details table { border-collapse: collapse; }
.details th { color: ${C.faint}; font: 11px ${FONT_TEXT}; text-align: left; font-weight: normal; padding: 0 14px 1px 0; }
.details td { color: ${C.secondary}; padding: 0 14px 0 0; white-space: nowrap; }
.details .more { color: ${C.faint}; font: 11px ${FONT_TEXT}; padding-top: 2px; }
.scrub { flex: none; display: flex; align-items: center; gap: 8px; padding: 5px 10px; border-top: 1px solid ${C.ruleFaint};
  background: ${C.deep}; font: 11.5px ${FONT_MONO}; color: ${C.secondary}; }
.scrub[hidden] { display: none; }
.scrub-btn { font: 11px ${FONT_TEXT}; color: ${C.parchment}; background: ${C.plate}; border: 1px solid ${C.rule};
  border-radius: 3px; padding: 1px 8px; height: 22px; cursor: pointer; flex: none; }
.scrub-btn:hover { border-color: ${C.bronze}; }
.scrub-range { flex: 1; min-width: 80px; width: auto; height: 18px; accent-color: ${C.bronze}; border: none; background: transparent; padding: 0; }
.scrub-step { flex: none; white-space: nowrap; color: ${C.faint}; }
`;

/** What a scene's plate says where the WebAssembly views cannot draw it. */
const SCENE_NOTICE = `A scene needs WebGPU and ${PRODUCTS.js.title} WebAssembly views, which this browser or server does not have`;
const HOVER_MS = 1000 / 30;

export class CaliperView extends HTMLElement {
  static get observedAttributes(): string[] {
    return ['src', 'view', 'kind', 'height', 'renderer', 'run-controls', 'link', 'details', 'wasm-base', 'no-scrubber'];
  }

  private sourceProp: StreamClient | null = null;
  private client: StreamClient | null = null;
  private acquired: string | null = null;
  private unlisten: (() => void) | null = null;
  private unlistenTimeline: (() => void) | null = null;
  private wasmPeerDetach: (() => void) | null = null;
  private names: string[] = [];
  private subs: number[] = [];
  private live: LiveView | null = null;
  private liveKind: Kind | null = null;
  private pending: SnapshotMsg | null = null;
  private current: SnapshotMsg | null = null;
  private resolved: DataView | null = null;
  private wanted: DataView | null = null;
  private gotData = false;
  private dirtyData = false;
  private raf = 0;
  private lastHover = 0;
  private msgTimer: ReturnType<typeof setTimeout> | null = null;
  private generation = 0;
  private built = false;
  private ro: ResizeObserver | null = null;
  private wasm: WasmHandle | null = null;
  private wasmReady = false;
  /** The header toggles of a view the WebAssembly views draw, by name. */
  private readonly wasmToggles = new Map<string, { el: HTMLElement; set(v: boolean): void }>();
  /** null until the view's kind is known; then which views draw it. */
  private drawer: 'wasm' | 'ts' | null = null;
  private deciding = false;
  private readonly picker = new Picker((dv) => this.pick(dv));
  /** 3.1: the run state badge, and Pause or Resume and Step with the attribute run-controls. */
  private readonly runBar = new RunBar(() => this.client, false, (r) => this.replied(r));
  private readonly root: ShadowRoot;
  private readonly parts: {
    name: HTMLElement; info: HTMLElement; tools: HTMLElement; reconnect: HTMLElement; retry: HTMLButtonElement; dot: HTMLElement;
    body: HTMLElement; overlay: HTMLCanvasElement; tip: HTMLElement; msg: HTMLElement; plate: HTMLElement; wasm: HTMLElement;
    details: HTMLElement; scrub: HTMLElement; scrubBtn: HTMLButtonElement; scrubRange: HTMLInputElement; scrubStep: HTMLElement;
  };
  /** 3.1: the linked selection this view draws, if one of its axes carries the selection's space. */
  private linked: { space: string; axis: LinkAxis; items: readonly number[] } | null = null;

  constructor() {
    super();
    this.root = this.attachShadow({ mode: 'open' });
    const el = <K extends keyof HTMLElementTagNameMap>(tag: K, cls: string) => {
      const e = document.createElement(tag);
      e.className = cls;
      return e;
    };
    this.parts = {
      name: el('span', 'name'), info: el('span', 'info'), tools: el('span', 'tools'), reconnect: el('span', 'reconnect'),
      retry: el('button', 'tool retry'), dot: el('span', 'dot'),
      body: el('div', 'body'), overlay: el('canvas', 'overlay'), tip: el('div', 'tip'), msg: el('div', 'msg'),
      plate: el('div', 'plate'), wasm: el('div', 'wasm'), details: el('div', 'details'),
      scrub: el('div', 'scrub'), scrubBtn: el('button', 'scrub-btn'), scrubRange: el('input', 'scrub-range'), scrubStep: el('span', 'scrub-step'),
    };
  }

  // --- public interface -------------------------------------------------------

  /** A StreamClient to read from instead of the socket named by src. */
  get source(): StreamClient | null {
    return this.sourceProp;
  }

  set source(c: StreamClient | null) {
    this.sourceProp = c;
    if (this.isConnected) this.reattach();
  }

  /** The resolved data view of the view, or the one asked for while none is resolved. */
  get dataView(): DataView | null {
    return this.resolved ?? this.wanted;
  }

  /** Asks the producer for a data view, as the picker does. */
  set dataView(dv: DataView | null) {
    const text = JSON.stringify(dv);
    if (!dv || text === JSON.stringify(this.resolved) || text === JSON.stringify(this.wanted)) return;
    this.wanted = dv;
    if (this.wasm) this.wasm.setDataView(dv);
    else if (this.client && this.subs.length) this.client.requestDataView(this.subs[0], dv);
  }

  /**
   * What draws the view: 'wasm' (Caliper's own view layer compiled to
   * WebAssembly), or 'canvas2d' (the element's own views).
   */
  get renderer(): string | null {
    if (this.wasm) return 'wasm';
    return this.live ? String(this.live.debug().renderer) : null;
  }

  /** Read-only state for tests and debugging. */
  debugState(): Record<string, unknown> {
    return {
      view: this.names.join(','), renderer: this.renderer, drawer: this.drawer, wasmReady: this.wasmReady,
      subs: [...this.subs], status: this.parts.dot.dataset.state, reconnecting: !!this.client?.reconnecting, dataView: this.dataView,
      adapter: this.wasm?.stats?.adapter ?? null, wasmStats: this.wasm?.stats ?? null, info: this.parts.info.textContent,
      linked: this.linked, details: this.parts.details.hidden ? null : this.parts.details.textContent,
      run: this.runBar.el.hidden ? null : this.runBar.el.querySelector('.badge')?.textContent ?? null,
      ...(this.wasm ? this.wasmDebug() : {}), ...(this.live?.debug() ?? {}),
    };
  }

  /** A WebAssembly view's counters and state under the names the TypeScript views use. */
  private wasmDebug(): Record<string, unknown> {
    const s = (this.wasm?.stats ?? {}) as Record<string, unknown>;
    const out: Record<string, unknown> = { kind: this.kind(), updates: s.updates ?? 0, selected: s.selected ?? 0 };
    let geo: {
      area: number[]; window: number[]; hover: number; cols: number; follow: boolean; log: boolean;
      dims?: number; camera?: number[]; rotate?: boolean; cues?: boolean; box?: string;
    } | undefined;
    try {
      geo = JSON.parse(String(s.geometry ?? '{}'))[this.names[0]];
    } catch {
      geo = undefined;
    }
    if (geo) {
      const [x, y, w, h] = geo.area, [x0, x1, y0, y1] = geo.window;
      out.area = { x, y, w, h };
      out.window = { x0, x1, y0, y1 };
      out.follow = geo.follow;
      out.logY = geo.log;
      const k = this.kind();
      out.hover = geo.hover < 0 ? null
        : k === 'heatmap' || k === 'image' ? { r: Math.floor(geo.hover / geo.cols), c: geo.hover % geo.cols } : geo.hover;
      if (geo.camera) {
        // A points view, under the TypeScript view's names.
        const [az, el, dist, radius] = geo.camera;
        out.dims = geo.dims;
        out.camera = { az, el, dist };
        out.rotate = geo.rotate;
        out.cues = geo.cues && geo.dims === 3 ? { attRef: dist, fadeW0: dist, fadeW1: dist + radius } : null;
        out.box = geo.box ?? '';
      }
    }
    return out;
  }

  /**
   * Returns the view to its state as it opened, when the WebAssembly views draw it: a points
   * camera fitted to the data's box, an image fitted to its area, a plot's axes following the
   * data on a linear scale, and no selection. False when the element's own views draw it.
   */
  resetView(): boolean {
    return this.wasm?.resetView?.() ?? false;
  }

  /** Retries a disconnected stream immediately when reconnecting. */
  retry(): void {
    this.client?.retryNow?.();
  }

  // --- 3.1: run controls ---------------------------------------------------------

  /** Pauses the run at its next checkpoint; resolves with the reply, or null when it could not be sent. */
  pause(): Promise<ControlReplyMsg | null> {
    return this.runBar.pause();
  }

  /** Resumes a paused run. */
  resume(): Promise<ControlReplyMsg | null> {
    return this.runBar.resume();
  }

  /** Runs n steps of the loop, then pauses. */
  step(n = 1): Promise<ControlReplyMsg | null> {
    return this.runBar.step(n);
  }

  // --- 3.1: linked selection -------------------------------------------------------

  /**
   * The item space each axis of the view carries, from VIEWS and the resolved
   * data view: a series' steps; the point dim of points; the rows and columns
   * of a heatmap or image (the cell's, in a mosaic).
   */
  private itemAxes(): Partial<Record<LinkAxis, string>> {
    const e = this.entry(), k = this.kind();
    if (!e || !k) return {};
    if (k === 'series') return e.items ? { steps: e.items } : {};
    const dv = this.resolved ?? e.default ?? {};
    const src = e.sources.find((s) => s.name === dv.source) ?? e.sources[0];
    if (!src) return {};
    const kept = src.dims.filter((d) => typeof dv.index?.[d.name] !== 'number' && !(dv.reduce && d.name in dv.reduce));
    if (k === 'points') {
      const d = kept[kept.length - 1];
      return d?.items ? { points: d.items } : {};
    }
    if (k === 'heatmap' || k === 'image') {
      const cells = dv.tile ? kept.filter((d) => d.name !== dv.tile) : kept;
      const out: Partial<Record<LinkAxis, string>> = {};
      if (cells[0]?.items) out.rows = cells[0].items;
      if (cells[1]?.items) out.columns = cells[1].items;
      return out;
    }
    return {};
  }

  /**
   * A selection's detail with its item space and items, when the attribute
   * link is set, the server announced selection and the selection is on an
   * axis with a space: the row ids of points, the source rows (else columns)
   * of a heatmap or image, the steps of a series. {} becomes a clear of the space.
   */
  private augment(detail: Record<string, unknown>): Record<string, unknown> {
    if (!this.hasAttribute('link') || !this.client?.capabilities?.includes(CAP.selection)) return detail;
    const ax = this.itemAxes(), k = this.kind();
    const cap = LIMITS.maxEventIndices;
    const range = (r: unknown) => {
      if (!Array.isArray(r)) return { items: [] as number[], truncated: false };
      const [a, b] = r as number[];
      const n = Math.max(0, Math.min(b - a, cap));
      return { items: Array.from({ length: n }, (_, i) => a + i), truncated: b - a > cap };
    };
    let space: string | undefined, sel: { items: number[]; truncated: boolean };
    if (k === 'points' && ax.points) {
      space = ax.points;
      sel = { items: ((detail.row_ids as number[]) ?? []).slice(), truncated: !!detail.truncated };
    } else if ((k === 'heatmap' || k === 'image') && (ax.rows || ax.columns)) {
      space = ax.rows ?? ax.columns;
      sel = range(ax.rows ? detail.rows : detail.cols);
    } else if (k === 'series' && ax.steps) {
      space = ax.steps;
      sel = range(detail.steps);
    } else {
      return detail;
    }
    return { ...detail, space, items: sel.items, ...(sel.truncated ? { truncated: true } : {}) };
  }

  /** The selection of the first space one of this view's axes carries, drawn by the view. */
  private refreshLink(): void {
    if (!this.hasAttribute('link')) {
      this.linked = null;
    } else {
      const ax = this.itemAxes();
      this.linked = null;
      for (const s of this.client?.selections?.values() ?? []) {
        const axis = (Object.keys(ax) as LinkAxis[]).find((a) => ax[a] === s.space);
        if (axis) {
          this.linked = { space: s.space, axis, items: s.items };
          break;
        }
      }
    }
    this.applyLink();
  }

  private applyLink(): void {
    const l = this.linked;
    if (this.wasm) this.wasm.setLink?.(l?.axis ?? '', l?.items ?? []);
    else this.live?.link?.(l?.axis ?? null, l?.items ?? []);
  }

  private selectionArrived(sel: SelectionMsg): void {
    if (!this.hasAttribute('link')) return;
    this.refreshLink();
    const mine = sel.view === this.names[0];
    if (mine || this.linked?.space === sel.space) {
      this.dispatchEvent(new CustomEvent('caliper-selection', { detail: sel, bubbles: true, composed: true }));
    }
    this.showDetails(sel);
  }

  /**
   * With the attribute details, the details of a selection made in this view
   * under it: one row per item, the script's fields as columns. A selection
   * of the same space made elsewhere, or an empty one, hides them.
   */
  private showDetails(sel: SelectionMsg): void {
    const box = this.parts.details;
    const shownSpace = box.dataset.space;
    const mine = sel.view === this.names[0];
    if (!this.hasAttribute('details') || !mine || !sel.items.length || (!sel.details && !sel.details_error)) {
      if (shownSpace === sel.space || !this.hasAttribute('details')) {
        box.hidden = true;
        box.replaceChildren();
        delete box.dataset.space;
      }
      return;
    }
    box.replaceChildren();
    box.dataset.space = sel.space;
    if (sel.details) {
      const t = document.createElement('table');
      const head = t.insertRow();
      for (const f of ['item', ...sel.details.fields]) {
        const th = document.createElement('th');
        th.textContent = f;
        head.append(th);
      }
      sel.details.items.forEach((item, i) => {
        const row = t.insertRow();
        for (const v of [item, ...sel.details!.values[i]]) {
          row.insertCell().textContent = v === null ? '' : typeof v === 'number' ? fmt(v, 6) : String(v);
        }
      });
      box.append(t);
    }
    const more = document.createElement('div');
    more.className = 'more';
    const n = sel.items.length, shown = sel.details?.items.length ?? 0;
    more.textContent = sel.details_error ? `No details: ${sel.details_error}`
      : n > shown ? `${n}${sel.truncated ? '+' : ''} items selected, the first ${shown} shown` : '';
    if (more.textContent) box.append(more);
    box.hidden = false;
    this.request('data');
  }

  private replied(r: ControlReplyMsg): void {
    this.dispatchEvent(new CustomEvent('caliper-reply', { detail: r, bubbles: true, composed: true }));
  }

  /** Resolves once pending drawing is done. */
  async settled(): Promise<void> {
    while (this.raf) await new Promise((r) => requestAnimationFrame(() => r(null)));
  }

  // --- lifecycle --------------------------------------------------------------

  connectedCallback(): void {
    if (!this.built) this.build();
    this.applyHeight();
    this.reattach();
  }

  disconnectedCallback(): void {
    this.detach();
    this.destroyLive();
  }

  attributeChangedCallback(name: string, old: string | null, value: string | null): void {
    if (!this.isConnected || old === value) return;
    if (name === 'height') this.applyHeight();
    else if (name === 'run-controls') this.runBar.setButtons(this.hasAttribute('run-controls'));
    else if (name === 'link') this.refreshLink();
    else if (name === 'details' && value === null) {
      this.parts.details.hidden = true;
      this.parts.details.replaceChildren();
    }
    else if (name === 'no-scrubber') this.syncScrubber();
    else if (name === 'src' || name === 'view' || name === 'renderer' || name === 'wasm-base') this.reattach();
    else if (name === 'kind') this.wasm ? this.reattach() : this.recreate();
  }

  private build(): void {
    this.built = true;
    const style = document.createElement('style');
    style.textContent = STYLE;
    const plate = this.parts.plate;
    const head = document.createElement('div');
    head.className = 'head';
    const p = this.parts;
    p.reconnect.hidden = true;
    p.retry.type = 'button';
    p.retry.textContent = 'Retry';
    p.retry.hidden = true;
    p.retry.addEventListener('click', () => this.retry());
    p.dot.setAttribute('role', 'status');
    head.append(p.name, this.picker.el, p.info, this.runBar.el, p.tools, p.reconnect, p.retry, p.dot);
    this.runBar.setButtons(this.hasAttribute('run-controls'));
    p.tip.hidden = true;
    p.wasm.hidden = true;
    p.body.append(p.wasm, p.overlay, p.tip, p.msg);
    p.details.hidden = true;
    p.scrubBtn.type = 'button';
    p.scrubBtn.textContent = 'Play';
    p.scrubBtn.addEventListener('click', () => {
      if (this.client instanceof ReplaySource) this.client.togglePlay();
    });
    p.scrubRange.type = 'range';
    p.scrubRange.min = '0';
    p.scrubRange.max = '0';
    p.scrubRange.value = '0';
    p.scrubRange.setAttribute('aria-label', 'Replay step');
    p.scrubRange.addEventListener('input', () => {
      if (this.client instanceof ReplaySource) {
        this.client.pause();
        this.client.seekIndex(Number(p.scrubRange.value));
      }
    });
    p.scrub.hidden = true;
    p.scrub.append(p.scrubBtn, p.scrubRange, p.scrubStep);
    plate.append(head, p.body, p.details, p.scrub);
    this.root.append(style, plate);
    this.ro = new ResizeObserver(() => {
      this.live?.resize();
      this.request('data');
    });
    this.ro.observe(p.body);
    document.fonts?.ready.then(() => this.request('data'));
  }

  private applyHeight(): void {
    const h = Number(this.getAttribute('height'));
    if (h > 0) this.style.setProperty('--caliper-view-height', `${h}px`);
    else this.style.removeProperty('--caliper-view-height');
  }

  // --- the stream -------------------------------------------------------------

  private reattach(): void {
    this.detach();
    this.destroyLive();
    this.gotData = false;
    this.current = this.pending = null;
    this.resolved = null;
    this.drawer = null;
    this.deciding = false;
    this.wasmReady = false;
    const gen = ++this.generation;
    const view = this.getAttribute('view') ?? '';
    const src = this.getAttribute('src');
    this.attach(gen, view, src);
  }

  /**
   * Decides, once the view's kind is known, what draws it. This is the one
   * statement of the rule, which docs/web/browser-elements.md ("Renderer
   * Selection") describes: renderer="auto" (the default) uses the
   * WebAssembly views for the kinds their loader lists when WebGPU gives an
   * adapter; "wasm" uses them for those kinds whatever the adapter; "ts" uses
   * this element's own views. The element's own views, which draw with
   * Canvas 2D, also draw a stream given through the source property, several
   * series in one plate, and anything the WebAssembly views fail to mount.
   */
  private async decide(gen: number): Promise<void> {
    const kind = this.kind();
    if (this.drawer || this.deciding || !kind) return;
    this.deciding = true;
    const mode = this.getAttribute('renderer') ?? 'auto';
    const src = this.getAttribute('src');
    const replay = this.client instanceof ReplaySource ? this.client : null;
    const base = resolveWasmBase(src ?? replay?.src ?? null, this.getAttribute('wasm-base'));
    let handle: WasmHandle | null = null;
    const allowWasm = (!this.sourceProp || replay !== null) && !!base && this.names.length === 1 && (mode === 'auto' || mode === 'wasm');
    if (allowWasm) {
      const kinds = await wasmKinds(base);
      const ok = !!kinds && kinds.includes(kind) && (mode === 'wasm' || (await hasAdapter()));
      if (ok && gen === this.generation) {
        handle = replay ? await this.mountWasmReplay(gen, replay, base, kind) : await this.mountWasm(src!, base, kind);
      }
    }
    if (gen !== this.generation) {
      handle?.destroy();
      return;
    }
    this.deciding = false;
    if (handle) {
      this.useWasm(handle);
      return;
    }
    this.parts.wasm.classList.remove('is-pending');
    this.parts.wasm.hidden = true;
    this.drawer = 'ts';
    // A scene is drawn only by the WebAssembly views on WebGPU (protocol 3.2 draft): the element's
    // own views do not draw scenes, so it subscribes to nothing and shows a notice in its place.
    if (kind !== 'scene') this.subscribe();
    this.views(this.client?.views ?? []);
  }

  private async mountWasmReplay(gen: number, replay: ReplaySource, base: string, kind: Kind): Promise<WasmHandle | null> {
    const view = this.names[0];
    this.parts.wasm.classList.add('is-pending');
    this.parts.wasm.hidden = false;
    let currentHandle: WasmHandle | null = null;
    const peer = replay.attachFramePeer((frame) => { currentHandle?.feedFrame?.(frame); });
    const handle = await mountWasm(this.parts.wasm, {
      src: '', view, kind, header: false, assetBase: base, feed: 'frames',
      onFrame: (bytes, h) => {
        currentHandle = h;
        peer.receive(bytes);
      },
      onSelect: (e) => {
        const event = 'detail' in e && 'type' in e ? e : { view, type: 'select', detail: e };
        this.dispatchEvent(new CustomEvent('caliper-select', { detail: event, bubbles: true, composed: true }));
      },
      onInfo: (facts) => {
        if (this.drawer !== 'wasm' && !this.deciding) return;
        const text = factsInfo(facts);
        if (text !== null) {
          this.parts.info.textContent = text;
          this.parts.info.title = text;
        }
        this.wasmRotateTool(facts);
      },
      onToggle: (name, on) => this.wasmToggles.get(name)?.set(on),
      augment: (detail) => this.augment(detail),
      onDataView: (dv) => {
        if (this.drawer !== 'wasm') return;
        this.resolved = dv;
        this.wanted = null;
        this.picker.show(dv);
        this.refreshLink();
      },
    });
    if (!handle || typeof handle.feedFrame !== 'function' || gen !== this.generation) {
      peer.detach();
      handle?.destroy();
      return null;
    }
    currentHandle = handle;
    this.wasmPeerDetach = peer.detach;
    return handle;
  }

  private mountWasm(src: string, base: string, kind: Kind): Promise<WasmHandle | null> {
    const view = this.names[0];
    this.parts.wasm.classList.add('is-pending');
    this.parts.wasm.hidden = false;
    return mountWasm(this.parts.wasm, {
      src, view, kind, header: false, assetBase: base,
      // The module sent the selection to the producer itself; the page hears it here.
      onSelect: (e) => {
        const event = 'detail' in e && 'type' in e ? e : { view, type: 'select', detail: e };
        this.dispatchEvent(new CustomEvent('caliper-select', { detail: event, bubbles: true, composed: true }));
      },
      onInfo: (facts) => {
        if (this.drawer !== 'wasm' && !this.deciding) return;
        const text = factsInfo(facts);
        if (text !== null) {
          this.parts.info.textContent = text;
          this.parts.info.title = text;
        }
        this.wasmRotateTool(facts);
      },
      onToggle: (name, on) => this.wasmToggles.get(name)?.set(on),
      augment: (detail) => this.augment(detail),
      // The reply to the module's own subscription or data view request.
      onDataView: (dv) => {
        if (this.drawer !== 'wasm') return;
        this.resolved = dv;
        this.wanted = null;
        this.picker.show(dv);
        this.refreshLink();
      },
    });
  }

  private useWasm(handle: WasmHandle): void {
    this.wasm = handle;
    this.drawer = 'wasm';
    this.wasmTools(handle);
    this.parts.overlay.hidden = true;
    this.parts.wasm.classList.add('is-pending');
    this.parts.wasm.hidden = false;
    if (this.wanted) handle.setDataView(this.wanted);
    const gen = this.generation;
    const finish = () => {
      if (gen !== this.generation) return;
      this.wasmReady = true;
      this.parts.wasm.classList.remove('is-pending');
      this.refreshLink();
      this.message(null);
      this.status();
      this.dispatchEvent(new CustomEvent('caliper-wasm-ready', { bubbles: false, composed: false }));
    };
    if (!handle.ready) {
      finish();
      return;
    }
    handle.ready.then(() => {
      if (gen !== this.generation) return;
      // Wait two animation frames after onReady so WebGPU renders settled ImGui/ImPlot
      // geometry onto the canvas before revealing it.
      requestAnimationFrame(() => {
        if (gen !== this.generation) return;
        requestAnimationFrame(() => finish());
      });
    });
    this.message('Waiting for data');
    this.status();
  }

  /**
   * The header toggles of a series or histogram the WebAssembly views draw,
   * the same buttons with the same names as the TypeScript views': log for
   * both, and follow for a series, which the view turns off itself when the
   * user pans or zooms and on again on a double click.
   */
  private wasmTools(handle: WasmHandle): void {
    const kind = this.kind();
    if (!handle.setToggle || (kind !== 'series' && kind !== 'histogram')) return;
    const set = (name: string) => (on: boolean) => handle.setToggle?.(name, on);
    const host = { tools: this.parts.tools };
    this.wasmToggles.set('log', toggle(host, 'log', kind === 'series' ? 'Log scale for y' : 'Log scale for counts', false, set('log')));
    if (kind === 'series') this.wasmToggles.set('follow', toggle(host, 'follow', 'Follow the newest values', true, set('follow')));
  }

  /**
   * The rotate toggle of 3-D points the WebAssembly views draw, as the
   * TypeScript view's: off until pressed, and turned off by the view itself
   * when a drag stops the turn. A 2-D view has none.
   */
  private wasmRotateTool(facts: ViewFacts): void {
    if (facts.kind !== 'points' || !this.wasm?.setToggle) return;
    const have = this.wasmToggles.get('rotate');
    if (facts.dims === 3 && !have) {
      const handle = this.wasm;
      this.wasmToggles.set('rotate', toggle({ tools: this.parts.tools }, 'rotate', 'Turn the view slowly; any drag stops it', false,
        (on) => handle.setToggle?.('rotate', on)));
    } else if (facts.dims !== 3 && have) {
      have.el.remove();
      this.wasmToggles.delete('rotate');
    }
  }

  /** The stream for the header: the element's shared client, without subscriptions until it draws itself. */
  private attach(gen: number, view: string, src: string | null): void {
    let client = this.sourceProp;
    if (!client && src) {
      client = acquire(src);
      this.acquired = src;
    }
    this.parts.name.textContent = view;
    this.parts.name.title = view;
    this.client = client;
    if (!client || !view) {
      this.status();
      this.message(client ? 'No view given' : 'Not connected');
      return;
    }
    const listener: StreamListener = {
      onStatus: () => {
        this.status();
        this.runBar.update();
      },
      onControls: () => this.runBar.update(),
      onSelection: (s) => this.selectionArrived(s),
      onSession: () => this.runBar.update(),
      onViews: (views) => this.views(views),
      onSnapshot: (s) => this.snapshot(s),
      onSeries: (d) => this.seriesDelta(d),
      onReply: (r) => {
        if (r.sub !== this.subs[0]) return;
        if (r.error) {
          this.message(`${r.error.message ?? r.error.code}`, true);
          if (this.resolved) this.picker.show(this.resolved);
        } else if (r.data_view) {
          this.resolved = r.data_view;
          this.wanted = null;
          this.picker.show(r.data_view);
          this.refreshLink();
        }
      },
      onError: (e) => {
        if (e.sub !== undefined && this.subs.includes(e.sub) && e.code !== 'unknown_view') this.message(e.message || e.code, true);
      },
    };
    this.unlisten = client.listen(listener);
    if (client instanceof ReplaySource) {
      this.unlistenTimeline = client.onTimeline(() => this.syncScrubber());
    }
    client.connect();
    if (gen !== this.generation) return;
    // Several series may share one plate: view="loss,val_loss".
    const known = (n: string) => client!.views.some((v) => v.name === n);
    this.names = view.includes(',') && !known(view) ? view.split(',').map((s) => s.trim()).filter(Boolean) : [view];
    this.views(client.views);
    this.status();
    this.runBar.update();
    this.syncScrubber();
  }

  private syncScrubber(): void {
    const p = this.parts;
    const replay = this.client instanceof ReplaySource ? this.client : null;
    const steps = replay?.steps ?? [];
    if (!replay || steps.length <= 1 || this.hasAttribute('no-scrubber')) {
      p.scrub.hidden = true;
      return;
    }
    p.scrub.hidden = false;
    p.scrubRange.max = String(steps.length - 1);
    p.scrubRange.value = String(replay.stepIndex);
    p.scrubBtn.textContent = replay.playing ? 'Pause' : 'Play';
    p.scrubStep.textContent = `step ${replay.currentStep} / ${steps[steps.length - 1]}`;
  }

  /** The element's own views draw: subscribe on the shared client. */
  private subscribe(): void {
    const client = this.client;
    if (!client) return;
    this.subs = this.names.map((n, i) => client.subscribe(n, i === 0 ? this.wanted ?? undefined : undefined));
  }

  private detach(): void {
    this.wasmPeerDetach?.();
    this.wasmPeerDetach = null;
    this.unlistenTimeline?.();
    this.unlistenTimeline = null;
    this.parts.scrub.hidden = true;
    this.parts.reconnect.hidden = true;
    this.parts.retry.hidden = true;
    if (this.wasm) {
      try {
        this.wasm.destroy();
      } catch (e) {
        console.warn('caliper-view:', e);
      }
      this.wasm = null;
      this.parts.info.textContent = '';
      this.parts.tools.replaceChildren();
      this.wasmToggles.clear();
    }
    this.parts.wasm.replaceChildren();
    this.parts.wasm.classList.remove('is-pending');
    this.parts.wasm.hidden = true;
    this.parts.overlay.hidden = false;
    if (this.client) for (const s of this.subs) this.client.unsubscribe(s);
    this.subs = [];
    this.unlisten?.();
    this.unlisten = null;
    if (this.acquired) release(this.acquired);
    this.acquired = null;
    this.client = null;
  }

  private entry(): ViewEntry | undefined {
    return this.client?.views.find((v) => v.name === this.names[0]);
  }

  private kind(): Kind | null {
    const attr = this.getAttribute('kind') as Kind | null;
    if (attr && attr in KIND_IDS) return attr;
    const e = this.entry();
    if (e) return kindName(e.kind);
    if (this.current) return kindName(this.current.kind);
    return null;
  }

  private views(_views: readonly ViewEntry[]): void {
    const e = this.entry();
    this.picker.offer(e);
    if (this.linked || this.client?.selections?.size) this.refreshLink();
    if (this.resolved) this.picker.show(this.resolved);
    if (!this.drawer) this.decide(this.generation);
    const k = this.kind();
    if (k === 'scene' && this.drawer === 'ts') {
      this.message(SCENE_NOTICE);
      return;
    }
    if (k && this.drawer === 'ts') this.ensureLive(k);
    if (this.gotData || this.wasmReady) return;
    if (this.client?.reconnecting) {
      this.message('Reconnecting to stream…');
      return;
    }
    const missing = !e && this.client?.state === 'open';
    this.message(missing ? `No view named ${this.names.join(', ')} yet` : 'Waiting for data');
  }

  private snapshot(s: SnapshotMsg): void {
    if (s.sub !== this.subs[0]) return;
    this.pending = s;
    if (!this.gotData) {
      this.gotData = true;
      this.message(null);
      this.status();
    }
    if (s.data_view && JSON.stringify(s.data_view) !== JSON.stringify(this.resolved) && !this.wanted) {
      this.resolved = s.data_view;
      this.picker.show(s.data_view);
    }
    const k = this.kind() ?? kindName(s.kind);
    if (k) this.ensureLive(k);
    this.request('data');
  }

  private seriesDelta(d: SeriesMsg): void {
    const curve = this.subs.indexOf(d.sub);
    if (curve < 0) return;
    if (!this.gotData) {
      this.gotData = true;
      this.message(null);
      this.status();
    }
    this.ensureLive('series');
    this.live?.series?.(d, curve);
    this.request('data');
  }

  private status(): void {
    const c = this.client;
    const drawn = this.drawer === 'wasm' ? this.wasmReady : this.gotData;
    const reconnecting = !!c?.reconnecting;
    const state = !c || c.state === 'ended' ? 'ended' : reconnecting ? 'reconnecting' : c.state === 'open' && drawn ? 'connected' : 'waiting';
    const dot = this.parts.dot;
    const prev = dot.dataset.state;
    if (prev !== state) {
      dot.dataset.state = state;
      dot.title = state === 'connected' ? 'Connected' : state === 'reconnecting' ? 'Reconnecting' : state === 'waiting' ? 'Waiting for data' : 'Ended';
      dot.setAttribute('aria-label', dot.title);
    }
    this.parts.reconnect.hidden = !reconnecting;
    this.parts.retry.hidden = !reconnecting;
    if (reconnecting) {
      const attempts = c?.retryCount ?? 0;
      const delay = c?.nextRetryDelayMs;
      this.parts.reconnect.textContent = 'Reconnecting';
      this.parts.reconnect.title = typeof delay === 'number'
        ? `Reconnecting (attempt ${attempts}, retry in ${(delay / 1000).toFixed(1)}s)`
        : attempts > 0 ? `Reconnecting (attempt ${attempts})` : 'Reconnecting';
    }
    if (state === 'ended' && !drawn) this.message('The stream has ended');
    else if (state === 'reconnecting' && !drawn) this.message('Reconnecting to stream…');
    else if (prev === 'reconnecting' && state === 'waiting' && !drawn) this.message('Waiting for data');
  }

  private pick(dv: DataView): void {
    this.wanted = dv;
    if (this.wasm) this.wasm.setDataView(dv);
    else if (this.client && this.subs.length) this.client.requestDataView(this.subs[0], dv);
    this.dispatchEvent(new CustomEvent('caliper-dataview', { detail: dv, bubbles: true, composed: true }));
  }

  // --- the live view ------------------------------------------------------------

  private ensureLive(kind: Kind): void {
    if (kind === 'scene') {
      this.message(SCENE_NOTICE);
      return;
    }
    if (this.liveKind === kind) return;
    this.destroyLive();
    const host = this.host();
    this.live = kind === 'series' ? new SeriesView(host, this.names)
      : kind === 'histogram' ? new HistogramView(host)
        : kind === 'points' ? new PointsView(host)
          : new HeatmapView(host, kind === 'image');
    this.liveKind = kind;
    this.applyLink();
    if (this.current && !this.pending) this.pending = this.current;
    this.request('data');
  }

  private destroyLive(): void {
    if (!this.live) return;
    this.live.destroy();
    this.live = null;
    this.liveKind = null;
    this.parts.tools.replaceChildren();
    this.parts.info.textContent = '';
    this.tooltip(null);
  }

  private recreate(): void {
    const k = this.liveKind;
    this.destroyLive();
    const kind = this.kind() ?? k;
    if (kind) this.ensureLive(kind);
  }

  private host(): ViewHost {
    const p = this.parts;
    return {
      name: this.names.join(', '),
      body: p.body,
      overlay: p.overlay,
      tools: p.tools,
      size: () => {
        const r = p.body.getBoundingClientRect();
        return { w: Math.max(1, r.width), h: Math.max(1, r.height), dpr: window.devicePixelRatio || 1 };
      },
      request: (what) => this.request(what),
      tooltip: (text, x, y) => this.tooltip(text, x, y),
      report: (type, detail) => this.report(type, detail),
      info: (text) => {
        p.info.textContent = text;
        p.info.title = text;
      },
    };
  }

  private request(what: 'data' | 'overlay'): void {
    if (what === 'data') this.dirtyData = true;
    if (!this.raf) this.raf = requestAnimationFrame(() => this.frame());
  }

  private frame(): void {
    this.raf = 0;
    const live = this.live;
    if (!live) return;
    if (this.pending) {
      const s = this.pending;
      this.pending = null;
      this.current = s;
      live.snapshot(s);
      this.dirtyData = true;
    }
    const data = this.dirtyData;
    this.dirtyData = false;
    live.draw(data);
  }

  // --- tooltips, messages and events --------------------------------------------

  private tooltip(text: string | null, x = 0, y = 0): void {
    const tip = this.parts.tip;
    if (text === null) {
      tip.hidden = true;
      return;
    }
    tip.textContent = text;
    tip.hidden = false;
    const bw = this.parts.body.clientWidth, bh = this.parts.body.clientHeight;
    const tw = tip.offsetWidth, th = tip.offsetHeight;
    let left = x + 14, top = y + 14;
    if (left + tw > bw - 4) left = Math.max(4, x - tw - 10);
    if (top + th > bh - 4) top = Math.max(4, y - th - 10);
    tip.style.left = `${left}px`;
    tip.style.top = `${top}px`;
  }

  private message(text: string | null, error = false): void {
    const m = this.parts.msg;
    if (this.msgTimer) clearTimeout(this.msgTimer);
    this.msgTimer = null;
    m.replaceChildren();
    m.className = error ? 'msg error' : 'msg';
    if (!text) return;
    const span = document.createElement('span');
    span.textContent = text;
    m.append(span);
    if (error) this.msgTimer = setTimeout(() => this.message(this.gotData ? null : this.client?.reconnecting ? 'Reconnecting to stream…' : 'Waiting for data'), 5000);
  }

  private report(type: 'select' | 'pick' | 'hover', detail: Record<string, unknown>): void {
    if (type === 'select') detail = this.augment(detail);
    const view = this.names[0];
    const event = { view, type, detail };
    if (type === 'select') this.dispatchEvent(new CustomEvent('caliper-select', { detail: event, bubbles: true, composed: true }));
    if (type === 'hover') {
      // At most 30 hovers per second reach the producer; a hover inside that
      // interval is dropped, not queued (wire protocol, Events).
      const now = performance.now();
      if (now - this.lastHover < HOVER_MS) return;
      this.lastHover = now;
    }
    this.send(event);
  }

  private send(event: { view: string; type: 'select' | 'pick' | 'hover'; detail: Record<string, unknown> }): void {
    const s = this.current;
    this.client?.sendEvent(event, this.subs[0], s?.seq, s?.data_view ?? this.resolved ?? undefined);
  }
}

export function define(): void {
  if (!customElements.get('caliper-view')) customElements.define('caliper-view', CaliperView);
}
