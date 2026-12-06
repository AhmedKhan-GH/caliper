// The programs of the scene panels in the browser's blueprint page: the instances
// of pieces (library, workspace and inline alike) that the app gives a viewer
// through panel.data (panel_data.h, viewer_programs), drawn by the WebAssembly
// views (web/wasm) on a canvas over each panel's content.
//
// The viewer token opens no stream, so each panel's module instance runs with
// feed "page": the page hands it the instance form of PROGRAM set and each
// new resource version, and the module checks them as it checks a relay of
// the stream: the pin's hash over the files, the manifest, imports and
// WebGPU's compile. A program of a foreign blueprint that nobody reviewed arrives
// without its files and stays in review here too.
//
// The module's files come from the app's own origin (GET /v0/blueprint/<name>,
// with the page's token in the query), as the page's CSP allows.
//
// Picks: a click on a program's item gives the item's fields (pick events of
// the module). The app writes a panel's `select` into a state and a pick into
// the panel's selection, but state.set and selection.set change the app's
// session, which the viewer origin may not do (design/command-layer.md). So a
// pick here stays local to the page: it sets the page's own copy of that
// state and selection, and the page sends the programs whose params read them
// their new values (PROGRAM op params). The app does not see it.

import { HTTP_API_PREFIX } from '../versions.gen.js';
import type { Rect } from './layout.js';
import type { PanelProgress } from './draw.js';
import type { Blueprint, BlueprintPanel } from './types.js';

export interface ViewerResource {
  resource: string; version?: string; format?: string; elements?: number | null; step: number; count: number; stride: number; width: number; height: number; base64: string;
}
export interface ViewerProgram {
  run_attached?: boolean;
  id: string;
  title: string | null;
  piece: { name: string; version: number; from: string };
  state: 'ready' | 'review' | 'refused';
  error: { code: string; message: string } | null;
  instance: Record<string, unknown> | null;
  params?: Record<string, number>;
  resources: ViewerResource[];
}

/** What the module reports of a program (web_programs.cpp, status_json). */
export interface ModuleProgram { id: string; panel: string; state: string; code: string; message: string; step?: number; frames?: number }

interface Handle {
  canvas: HTMLCanvasElement;
  ready: Promise<void>;
  readonly stats: { programs?: string | ModuleProgram[]; [k: string]: unknown };
  feedProgram(p: Record<string, unknown>): boolean;
  feedResource(r: Omit<ViewerResource, 'base64'> & { program: string }, bytes: Uint8Array): boolean;
  select(picks: { program: string; item: number; index: number[]; newest: boolean }[]): boolean;
  setStarting(scene: Record<string, unknown>): boolean;
  setCursor?(step: number, live: boolean): boolean;
  clearResources?(): boolean;
  destroy(): void;
}
interface Loader {
  mountCaliperViews(container: HTMLElement, options: Record<string, unknown>): Promise<Handle>;
  preloadCaliperViews?(assetBase?: string, assetQuery?: string): Promise<unknown>;
}

/** A pick of a program's item (live_views_scene.cpp, program_pick_detail). */
export interface ProgramPick { program: string; item: number; step: number; fields: Record<string, number>; index: number[] }

/** A reference in a program's params (blueprint version 1): state, selection or control. */
type Ref = { state?: string; selection?: string; control?: string; field?: string; entity?: string; default?: unknown };

// One resource holds at most 256 MiB before base64 encoding: a published texture of 8,192 by 8,192
// RGBA8 or R32 texels (kPublishedTextureBytesMax, docs/reference/piece-format.md). A published buffer
// has the lower limit of 128 MiB (kPublishedResourceBytesMax).
const MAX_RESOURCE_B64 = Math.ceil((256 * 1024 * 1024) / 3) * 4;
const KEEP_DEFAULT = 256;
const KEEP_MAX = 4096;

function keepLimitOf(p: ViewerProgram, resource: string): number {
  const manifest = (p.instance as { manifest?: { resources?: { id?: unknown; keep?: unknown }[] } } | null)?.manifest;
  const res = Array.isArray(manifest?.resources) ? manifest.resources.find((r) => r?.id === resource) : undefined;
  const raw = typeof res?.keep === 'number' && Number.isFinite(res.keep) ? Math.trunc(res.keep) : KEEP_DEFAULT;
  return Math.max(1, Math.min(KEEP_MAX, raw));
}

function resourceToken(r: ViewerResource): string {
  if (typeof r.version === 'string' && r.version.length > 0) return `v:${r.version}`;
  const b64 = r.base64;
  let h = 0x811c9dc5;
  const stride = b64.length > 65536 ? Math.ceil(b64.length / 4096) : 1;
  for (let i = 0; i < b64.length; i += stride) {
    h ^= b64.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  const head = b64.slice(0, 16);
  const tail = b64.length > 16 ? b64.slice(-16) : '';
  return `b:${b64.length}:${r.count}:${r.stride}:${h.toString(16)}:${head}:${tail}`;
}

function bytesOf(b64: string): Uint8Array | null {
  if (b64.length > MAX_RESOURCE_B64) return null;
  try {
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  } catch {
    return null;
  }
}

/** A panel's starting camera as the app reads it: view_camera (an orbit's keys or a saved view's name) and views. */
function startingOf(panel: BlueprintPanel): Record<string, unknown> {
  const o = (panel.options ?? {}) as Record<string, unknown>;
  const out: Record<string, unknown> = {};
  if (o.view_camera && (typeof o.view_camera === 'object' || typeof o.view_camera === 'string')) out.view_camera = o.view_camera;
  if (Array.isArray(o.views)) out.views = o.views;
  return out;
}

class PanelMount {
  readonly box: HTMLDivElement;
  handle: Handle | null = null;
  ready = false;
  failed = '';
  starting: Promise<void> | null = null;
  stage = 'idle';
  stageLabel = '';
  stageDone: number | null = null;
  stageTotal: number | null = null;
  startedAtMs = 0;
  readonly fed = new Map<string, string>();                    // program id -> pin hash it was set with
  readonly params = new Map<string, string>();                 // program id -> params JSON last sent
  readonly versions = new Map<string, Map<number, string>>();  // program/resource -> (step -> lightweight version token)
  programs: ViewerProgram[] = [];
  pick: ProgramPick | null = null;
  camera = '';                                     // the starting camera last given, as JSON text
  lastCursor = '';                                 // the cursor step:live last sent to the module

  constructor(readonly panel: string, area: HTMLElement) {
    this.box = document.createElement('div');
    this.box.dataset.panel = panel;
    this.box.style.position = 'absolute';
    this.box.style.display = 'none';
    area.append(this.box);
  }
}

export class ProgramViews {
  private readonly mounts = new Map<string, PanelMount>();
  private loader: Promise<Loader> | null = null;
  /** The page's own state and selections, which its picks write (never the app's). */
  readonly localState: Record<string, unknown> = {};
  readonly localPicks: Record<string, ProgramPick> = {};
  /** Every pick the page saw, newest last (at most 32), for a test or a reader. */
  readonly picks: { panel: string; detail: ProgramPick }[] = [];
  private blueprint: Blueprint | null = null;
  private cursor: { step: number; live: boolean } | null = null;

  /** `assetToken` gives the token for the views' files, which goes in their addresses. */
  constructor(private readonly area: HTMLElement, private readonly base: URL, private readonly assetToken: () => string,
              private readonly onChange: () => void) {}

  setCursor(step: number, live: boolean): void {
    if (!Number.isFinite(step)) return;
    const s = Math.trunc(step);
    const lv = Boolean(live);
    if (this.cursor && this.cursor.step === s && this.cursor.live === lv) return;
    this.cursor = { step: s, live: lv };
    for (const m of this.mounts.values()) this.feed(m);
  }

  clearCursor(): void {
    this.cursor = null;
    for (const m of this.mounts.values()) m.lastCursor = '';
  }

  clearResources(): void {
    for (const m of this.mounts.values()) {
      m.programs = m.programs.map((p) => ({ ...p, resources: [] }));
      m.versions.clear();
      m.handle?.clearResources?.();
    }
  }

  private applyCursor(m: PanelMount): void {
    if (!m.handle || !this.cursor || typeof m.handle.setCursor !== 'function') return;
    const key = `${this.cursor.step}:${this.cursor.live ? 1 : 0}`;
    if (m.lastCursor === key) return;
    if (m.handle.setCursor(this.cursor.step, this.cursor.live)) m.lastCursor = key;
  }

  setBlueprint(blueprint: Blueprint | null): void {
    this.blueprint = blueprint;
    for (const [id, m] of this.mounts)
      if (!blueprint?.panel?.some((p) => p.id === id && p.primitive === 'scene')) {
        m.handle?.destroy();
        m.box.remove();
        this.mounts.delete(id);
      }
  }

  private load(): Promise<Loader> {
    if (!this.loader) {
      const url = new URL(`/${HTTP_API_PREFIX}/blueprint/caliper-views-loader.js?token=${encodeURIComponent(this.assetToken())}`, this.base).href;
      this.loader = import(/* @vite-ignore */ url) as Promise<Loader>;
      this.loader.catch(() => { this.loader = null; });
    }
    return this.loader;
  }

  /** The programs panel.data gave for a scene panel; mounts its module on first use. */
  update(panel: BlueprintPanel, programs: ViewerProgram[]): void {
    let m = this.mounts.get(panel.id);
    if (!programs.length) {
      if (m) {
        m.programs = [];
        m.box.style.display = 'none';
        this.feed(m);
      }
      return;
    }
    if (!m) {
      m = new PanelMount(panel.id, this.area);
      this.mounts.set(panel.id, m);
    }
    m.programs = programs;
    if (!m.handle && !m.starting && !m.failed) m.starting = this.start(m, panel);
    if (m.handle) {
      // A starting camera that the blueprint changed moves a camera the person has not moved, as in the app.
      const start = startingOf(panel);
      if (JSON.stringify(start) !== m.camera && m.handle.setStarting(start)) m.camera = JSON.stringify(start);
      this.feed(m);
    }
  }

  private async start(m: PanelMount, panel: BlueprintPanel): Promise<void> {
    m.startedAtMs = performance.now();
    m.stage = 'script';
    m.stageLabel = 'Loading renderer script';
    m.stageDone = 1;
    m.stageTotal = 3;
    this.onChange();
    try {
      if (!('gpu' in navigator)) throw new Error('This browser has no WebGPU.');
      const loader = await this.load();
      const assetBase = new URL(`/${HTTP_API_PREFIX}/blueprint/`, this.base).href;
      const assetQuery = `?token=${encodeURIComponent(this.assetToken())}`;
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
      const o = (panel.options ?? {}) as Record<string, unknown>;
      // The panel's scene options as the app's blueprint runtime reads them: up (+z when absent), labels, scale bar
      // and the starting camera.
      const scene: Record<string, unknown> = { space: '3d', units: 'm', up: typeof o.up === 'string' ? o.up : '+z' };
      if (typeof o.labels === 'boolean') scene.labels = o.labels;
      if (typeof o.scale_bar === 'boolean') scene.scale_bar = o.scale_bar;
      Object.assign(scene, startingOf(panel));
      m.camera = JSON.stringify(startingOf(panel));
      m.handle = await loader.mountCaliperViews(m.box, {
        view: panel.id, kind: 'scene', header: false, feed: 'page', scene,
        assetBase,
        assetQuery,
        onEvent: (e: { view: string; type: string; detail: unknown }) => this.onEvent(panel.id, e.type, e.detail),
      });
      // The module starts its WebGPU device after the mount returns: it takes programs once ready.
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

  /** Hands the module what changed: a new pin, new params, new resource versions. */
  private feed(m: PanelMount): void {
    const h = m.handle;
    if (!h) return;
    const wanted = new Set(m.programs.filter((p) => p.state === 'ready').map((p) => p.id));
    for (const id of [...m.fed.keys()])
      if (!wanted.has(id) && h.feedProgram({ op: 'remove', id })) {
        m.fed.delete(id);
        m.params.delete(id);
        for (const key of [...m.versions.keys()]) if (key.startsWith(`${id}/`)) m.versions.delete(key);
      }
    for (const p of m.programs) {
      if (p.state !== 'ready' || !p.instance) continue;
      const pin = JSON.stringify([(p.instance as { piece?: unknown }).piece ?? null, p.run_attached]);
      const params = { ...(p.params ?? {}), ...this.localParams(p.id) };
      // Each is marked as sent only when the module took it, so a later round sends it again.
      if (m.fed.get(p.id) !== pin) {
        if (!h.feedProgram({ ...p.instance, params, run_attached: p.run_attached })) continue;
        m.fed.set(p.id, pin);
        m.params.set(p.id, JSON.stringify(params));
        for (const k of [...m.versions.keys()]) if (k.startsWith(`${p.id}/`)) m.versions.delete(k);
      } else if (m.params.get(p.id) !== JSON.stringify(params)) {
        if (h.feedProgram({ op: 'params', id: p.id, params })) m.params.set(p.id, JSON.stringify(params));
      }
      for (const r of p.resources) {
        const resKey = `${p.id}/${r.resource}`;
        let sent = m.versions.get(resKey);
        if (!sent) {
          sent = new Map<number, string>();
          m.versions.set(resKey, sent);
        }
        const tok = resourceToken(r);
        if (sent.get(r.step) === tok) continue;
        const bytes = bytesOf(r.base64);
        if (!bytes || bytes.length !== r.count * r.stride) continue;
        const { base64: _, ...meta } = r;
        if (h.feedResource({ ...meta, program: p.id }, bytes)) {
          sent.set(r.step, tok);
          const keep = keepLimitOf(p, r.resource);
          while (sent.size > keep) {
            let oldest = Infinity;
            for (const s of sent.keys()) if (s < oldest) oldest = s;
            if (!Number.isFinite(oldest)) break;
            sent.delete(oldest);
          }
        }
      }
    }
    this.applyCursor(m);
  }

  /** The values of a program's params that read the page's own picks and state. */
  private localParams(programId: string): Record<string, number> {
    const out: Record<string, number> = {};
    const prog = this.blueprint?.program?.find((p) => p.id === programId);
    for (const [name, place] of Object.entries(prog?.params ?? {})) {
      if (!place || typeof place !== 'object') continue;
      const r = place as Ref;
      let v: unknown;
      if (r.state === 'cursor' && this.cursor) {
        if (r.field === 'live') v = this.cursor.live;
        else if (!r.field || r.field === 'step') v = this.cursor.step;
      } else if (r.state !== undefined) {
        v = this.localState[r.state];
      } else if (r.selection !== undefined) {
        const pick = this.localPicks[r.selection];
        v = pick ? (r.field ? pick.fields?.[r.field] : pick.item) : undefined;
      }
      if (typeof v === 'number' && Number.isFinite(v)) out[name] = v;
      else if (typeof v === 'boolean') out[name] = v ? 1 : 0;
    }
    return out;
  }

  private onEvent(panelId: string, type: string, detail: unknown): void {
    if (type !== 'pick' || !detail || typeof detail !== 'object') return;
    const d = detail as ProgramPick;
    if (typeof d.program !== 'string') return;
    this.picks.push({ panel: panelId, detail: d });
    if (this.picks.length > 32) this.picks.shift();
    this.localPicks[panelId] = d;
    // The panel's `select` writes a field of the pick into a state, here in the page's own copy.
    const write = (this.blueprint?.panel?.find((p) => p.id === panelId)?.options as { select?: { state?: string; field?: string } } | undefined)?.select;
    if (write?.state && write.field && typeof d.fields?.[write.field] === 'number') this.localState[write.state] = d.fields[write.field];
    // The linked selection, as the app's draw host gives it: each panel's pick, the newest marked.
    const sel = Object.entries(this.localPicks).map(([panel, p]) => ({ program: p.program, item: p.item,
      index: Array.isArray(p.index) ? p.index.slice(0, 4) : [-1, -1, -1, -1], newest: panel === panelId }));
    for (const m of this.mounts.values()) {
      this.feed(m);
      m.handle?.select(sel);
    }
    this.onChange();
  }

  /** Places a panel's module canvas over its content, or hides it when the panel is not shown. */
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
    for (const [id, m] of this.mounts) if (!except.has(id)) m.box.style.display = 'none';
  }

  has(panelId: string): boolean {
    return (this.mounts.get(panelId)?.programs.length ?? 0) > 0;
  }

  private moduleProgramsOf(m: PanelMount): ModuleProgram[] {
    const raw = m.handle?.stats.programs as unknown;
    try {
      return typeof raw === 'string' ? JSON.parse(raw) as ModuleProgram[] : Array.isArray(raw) ? raw as ModuleProgram[] : [];
    } catch {
      return [];
    }
  }

  hasDrawnFrame(panelId: string): boolean {
    const m = this.mounts.get(panelId);
    if (!m || !m.ready || !m.programs.length) return false;
    return this.moduleProgramsOf(m).some((p) => (p.frames ?? 0) >= 1);
  }

  /** Browser-side loading / shader compile / first-frame progress for a scene panel, or null once drawn. */
  progressOf(panelId: string, nowMs: number): PanelProgress | null {
    const m = this.mounts.get(panelId);
    if (!m || !m.programs.length) return null;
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
    const mod = this.moduleProgramsOf(m);
    if (mod.some((p) => (p.frames ?? 0) >= 1)) return null;
    const refused = mod.find((p) => p.state === 'refused');
    if (refused && mod.every((p) => p.state === 'refused')) {
      return {
        active: true,
        error: true,
        stage: 'error',
        label: 'Program refused',
        detail: refused.message || refused.code,
      };
    }
    const checking = mod.some((p) => p.state === 'checking');
    return {
      active: true,
      error: false,
      stage: checking ? 'compiling' : 'first_frame',
      label: checking ? 'Compiling shaders' : 'Waiting for first frame',
      elapsedS,
    };
  }

  /** A panel's state for the page to show over its content, or null while it draws. */
  stateOf(panelId: string): { label: string; detail: string } | null {
    const m = this.mounts.get(panelId);
    if (!m) return null;
    if (m.failed) return { label: 'No program views', detail: m.failed };
    const review = m.programs.find((p) => p.state === 'review');
    if (review && m.programs.every((p) => p.state !== 'ready')) return { label: 'Program in review', detail: review.id };
    const refused = m.programs.find((p) => p.state === 'refused');
    if (refused && m.programs.every((p) => p.state !== 'ready')) return { label: 'Program refused', detail: refused.error?.code ?? refused.id };
    return null;
  }

  /** What a test reads: each panel's programs as the app gave them and as the module reports them. */
  debug(): Record<string, { mounted: boolean; failed: string;
    programs: { id: string; state: string; code: string; module: string; step: number; frames: number;
      params: Record<string, unknown> | null }[];
    pick: ProgramPick | null }> {
    const out: ReturnType<ProgramViews['debug']> = {};
    for (const [id, m] of this.mounts) {
      // The module publishes its programs as JSON text (web_programs.cpp, status_json).
      const raw = m.handle?.stats.programs as unknown;
      let mod: ModuleProgram[] = [];
      try {
        mod = typeof raw === 'string' ? JSON.parse(raw) as ModuleProgram[] : Array.isArray(raw) ? raw as ModuleProgram[] : [];
      } catch { /* not yet published */ }
      out[id] = {
        mounted: !!m.handle, failed: m.failed, pick: this.localPicks[id] ?? null,
        programs: m.programs.map((p) => {
          const s = mod.find((q) => q.id === p.id);
          const sent = m.params.get(p.id);
          return { id: p.id, state: p.state, code: p.error?.code ?? s?.code ?? '', module: s?.state ?? '', step: s?.step ?? -1,
            frames: s?.frames ?? 0, params: sent ? JSON.parse(sent) as Record<string, unknown> : null };
        }),
      };
    }
    return out;
  }

  /** The module canvas of a panel, for a test that reads its pixels. */
  canvasOf(panelId: string): HTMLCanvasElement | null {
    return this.mounts.get(panelId)?.handle?.canvas ?? null;
  }
}
