// A panel made ready to draw from the data the app sends (panel.data): the
// browser's part of the native runtime's prepare_panel()
// (src/host/blueprint_runtime/blueprint_prepare.cpp). The app has resolved the panel,
// run its transforms and bounded its data; here the names, labels, the
// header's info string, the colours of grids and points, the class-label rule,
// the table's formats and the states are made with the same rules.

import {
  BLUEPRINT_NO_OPEN_BLUEPRINT,
  PANEL_NOT_FOUND,
  PREFIX_LOADER,
  PREFIX_TRANSFORM,
  RESOLVE_CYCLE,
  RESOLVE_NOT_A_TENSOR,
  RESOLVE_NOT_TABULAR,
  RESOLVE_QUERY_FAILED,
  RESOLVE_TIMEOUT,
  RESOLVE_TOO_LARGE,
  RESOLVE_UNAVAILABLE,
  RESOLVE_UNKNOWN_COLUMN,
  RESOLVE_UNKNOWN_SOURCE,
} from '../codes.gen.js';
import { lutIndex } from '../render/colormap.js';
import { isBlueprintColormapName, blueprintColormapLut, type BlueprintColormapName } from '../render/colormaps.gen.js';
import {
  cellText, columnFormat, fmt4, formatBoundText, numericType, parseBoundText, withCommas, type ParsedBoundText,
} from './format.js';
import { bindingName, panelTitle } from './layout.js';
import { classRgb } from './look.js';
import {
  decodeArray, type Blueprint, type BlueprintPanel, type BlueprintReference, type BlueprintStateVar,
  type BoundFieldSpec, type HeatmapData, type HistogramData, type ImageData, type PanelDataResult,
  type PointsData, type SceneData, type SeriesData, type TableData, type TextData, type UiPiecePayload,
  type UiPiecePick,
} from './types.js';
import type { ViewerProgram } from './programs.js';

export interface PanelState { label: string; detail: string }

export interface PreparedSeries {
  lines: { name: string; x: Float64Array; y: Float64Array }[];
  xName: string;
}

export interface PreparedGrid {
  rows: number; cols: number; sourceRows: number; sourceCols: number; strideR: number; strideC: number;
  rgba: Uint8ClampedArray; values: Float32Array | null; vmin: number; vmax: number; colormap: string; channels: number;
}

export interface PreparedPoints {
  threeD: boolean; x: Float32Array; y: Float32Array; z: Float32Array | null;
  rgba: Uint8ClampedArray | null; scale: Float32Array | null;
  cmin: number; cmax: number; colormap: string; classes: number[]; colorName: string; total: number;
}

export interface PreparedHistogram { counts: number[]; lo: number; hi: number }

export interface PreparedTable { columns: string[]; numeric: boolean[]; cells: string[][] }

export interface PreparedText {
  text: string;
  value: string;
  hasValue: boolean;
  bound: boolean;
  hasBoundValue: boolean;
  rawValue: unknown;
  serverFields: Record<string, unknown>;
  parsedFormat: ParsedBoundText | null;
  fieldSpecs: Record<string, BoundFieldSpec>;
  stateDefaults: Record<string, unknown>;
  controlStates: Record<string, string>;
}

/** Browser-local overrides for bound-text evaluation without an HTTP round-trip. */
export interface BoundTextLive {
  localState?: Record<string, unknown>;
  localPicks?: Record<string, UiPiecePick | null>;
  programPicks?: Record<string, UiPiecePick | null>;
}

const hasOwn = (obj: object, key: string): boolean => Object.prototype.hasOwnProperty.call(obj, key);

function stateInitialValue(s: BlueprintStateVar): unknown {
  if (s.default !== undefined && s.default !== null) return s.default;
  switch (s.type) {
    case 'number': return 0;
    case 'integer': return s.choices?.length ? s.choices[0] : 0;
    case 'boolean': return false;
    case 'text': return s.choices?.length ? s.choices[0] : '';
    case 'range': return [s.min ?? 0, s.max ?? 0];
    case 'list': return [];
    default: return null;
  }
}

function pairField(v: unknown, field?: string): unknown {
  if (!field) return v;
  if (!Array.isArray(v) || v.length !== 2) return null;
  if (field === 'lo') return v[0];
  if (field === 'hi') return v[1];
  return null;
}

function pickField(pick: UiPiecePick, field?: string): unknown {
  if (!field) return pick.item ?? pick.index ?? pick;
  if (pick.fields && hasOwn(pick.fields, field)) return pick.fields[field];
  const rec = pick as Record<string, unknown>;
  return hasOwn(rec, field) ? rec[field] : null;
}

/** Evaluates a bound text panel by merging live browser overrides, server fields, state defaults, and ref fallbacks. */
export function resolveBoundText(X: PreparedText, live?: BoundTextLive): string {
  if (!X.parsedFormat) return '';
  const values: Record<string, unknown> = {};
  const localState = live?.localState;
  const localPicks = live?.localPicks;
  const programPicks = live?.programPicks;

  for (const [name, spec] of Object.entries(X.fieldSpecs)) {
    if (typeof spec === 'string') {
      values[name] = hasOwn(X.serverFields, name) ? X.serverFields[name] : null;
      continue;
    }
    if (!spec || typeof spec !== 'object') {
      values[name] = null;
      continue;
    }
    const ref = spec as BlueprintReference;
    let val: unknown = null;
    if (ref.state !== undefined) {
      if (localState && hasOwn(localState, ref.state)) {
        val = pairField(localState[ref.state], ref.field);
      } else if (hasOwn(X.serverFields, name) && X.serverFields[name] !== null && X.serverFields[name] !== undefined) {
        val = X.serverFields[name];
      } else if (hasOwn(X.stateDefaults, ref.state)) {
        val = pairField(X.stateDefaults[ref.state], ref.field);
      }
    } else if (ref.selection !== undefined) {
      if (localPicks && hasOwn(localPicks, ref.selection)) {
        const pick = localPicks[ref.selection];
        if (pick && (ref.entity === undefined || pick.entity === ref.entity)) {
          val = pickField(pick, ref.field);
        }
      } else if (programPicks && hasOwn(programPicks, ref.selection)) {
        const pick = programPicks[ref.selection];
        if (pick && (ref.entity === undefined || pick.entity === ref.entity)) {
          val = pickField(pick, ref.field);
        }
      } else if (hasOwn(X.serverFields, name)) {
        val = X.serverFields[name];
      }
    } else if (ref.control !== undefined) {
      const boundState = hasOwn(X.controlStates, ref.control) ? X.controlStates[ref.control] : undefined;
      if (boundState !== undefined && localState && hasOwn(localState, boundState)) {
        val = pairField(localState[boundState], ref.field);
      } else if (hasOwn(X.serverFields, name) && X.serverFields[name] !== null && X.serverFields[name] !== undefined) {
        val = X.serverFields[name];
      } else if (boundState !== undefined && hasOwn(X.stateDefaults, boundState)) {
        val = pairField(X.stateDefaults[boundState], ref.field);
      }
    } else if (hasOwn(X.serverFields, name)) {
      val = X.serverFields[name];
    }
    if ((val === null || val === undefined) && ref.default !== undefined) {
      val = ref.default;
    }
    values[name] = val ?? null;
  }

  if (X.hasBoundValue) values.value = X.rawValue ?? null;
  return formatBoundText(X.parsedFormat, values);
}

export interface PreparedPanel {
  id: string;
  title: string;
  primitive: BlueprintPanel['primitive'];
  state: PanelState | null;
  info: string;
  xLabel: string; yLabel: string; zLabel: string;
  xLog: boolean; yLog: boolean;
  xRange: [number, number] | null; yRange: [number, number] | null;
  series?: PreparedSeries;
  grid?: PreparedGrid;
  points?: PreparedPoints;
  histogram?: PreparedHistogram;
  table?: PreparedTable;
  text?: PreparedText;
  /** A scene panel: the instances of pieces it draws (programs.ts), and its live scene's name. */
  programs?: ViewerProgram[];
  scene?: string | null;
  /** A UI panel: the UI piece payload rendered by UiPieceViews (ui_pieces.ts). */
  uiPiece?: UiPiecePayload;
  bounds: string[];
  sourceGate?: PanelDataResult['source_gate'];
  hasCompleteFrame?: boolean;
  shownStep?: number | null;
}

/** The catalog id at the root of a source's chain of `from`, "sql" for a query, or the id itself. */
export function sourceOrigin(blueprint: Blueprint, sourceId: string): string {
  let id = sourceId;
  for (let hops = 0; hops < 64; hops++) {
    const src = (blueprint.source ?? []).find((s) => s.id === id);
    if (!src) return sourceId;
    if (src.catalog !== undefined) return src.catalog;
    if (src.sql !== undefined) return 'sql';
    if (src.from === undefined) return sourceId;
    id = src.from;
  }
  return sourceId;
}

/** The state of a resolver error code (panel_state_for_error). */
export function stateForError(code: string, detail: string): PanelState {
  const d = detail || code;
  if (code === RESOLVE_UNAVAILABLE) return { label: 'Source offline', detail: d };
  if (code === RESOLVE_TOO_LARGE) return { label: 'Data too large', detail: d };
  if (code === RESOLVE_QUERY_FAILED || code === RESOLVE_TIMEOUT) return { label: 'Query error', detail: d };
  if (code === RESOLVE_UNKNOWN_COLUMN) return { label: 'Missing column', detail: d };
  if (code === RESOLVE_UNKNOWN_SOURCE || code === RESOLVE_CYCLE) return { label: 'Missing source', detail: d };
  if (code === PANEL_NOT_FOUND) return { label: 'Missing panel', detail: d };
  if (code === BLUEPRINT_NO_OPEN_BLUEPRINT) return { label: 'No blueprint', detail: d };
  if (code === RESOLVE_NOT_TABULAR || code === RESOLVE_NOT_A_TENSOR) return { label: 'Mismatched data', detail: d };
  if (code.startsWith(PREFIX_TRANSFORM)) return { label: 'Transform error', detail: d };
  if (code.startsWith(PREFIX_LOADER)) return { label: 'Missing data', detail: d };
  return { label: 'Data error', detail: d };
}

/**
 * Whether a colour vector holds class labels: an integer type, and only whole
 * values from 0 to 255 with at most 16 distinct ones (the blueprint format's rule,
 * as the native runtime applies it). Returns the labels in order, or null.
 */
export function classLabels(values: ArrayLike<number>, integer: boolean): number[] | null {
  if (!integer) return null;
  const seen = new Uint8Array(256);
  let distinct = 0;
  for (let i = 0; i < values.length; i++) {
    const x = values[i];
    if (!Number.isFinite(x)) continue;
    if (x < 0 || x > 255 || x !== Math.floor(x)) return null;
    if (!seen[x]) {
      seen[x] = 1;
      if (++distinct > 16) return null;
    }
  }
  if (!distinct) return null;
  const out: number[] = [];
  for (let i = 0; i < 256; i++) if (seen[i]) out.push(i);
  return out;
}

/** The colormap's ends: a flat range widens by 0.5 each way, no finite values give [0, 1]. */
function settle(lo: number, hi: number): [number, number] {
  if (!(hi >= lo)) return [0, 1];
  if (hi === lo) return [lo - 0.5, hi + 0.5];
  return [lo, hi];
}

const cmapName = (name: string | undefined, fallback: BlueprintColormapName): BlueprintColormapName =>
  isBlueprintColormapName(name) ? name : fallback;

/** The 256-entry table of a blueprint colormap (all 16 built-in maps). */
export function lut(name: string): Uint8Array {
  return blueprintColormapLut(isBlueprintColormapName(name) ? name : 'viridis');
}

const f32 = Math.fround;

function mapValues(values: ArrayLike<number>, vmin: number, vmax: number, table: Uint8Array, out: Uint8ClampedArray): void {
  for (let i = 0; i < values.length; i++) {
    const k = lutIndex(values[i], vmin, vmax) * 4;
    out[i * 4] = table[k];
    out[i * 4 + 1] = table[k + 1];
    out[i * 4 + 2] = table[k + 2];
    out[i * 4 + 3] = table[k + 3];
  }
}

export function preparePanel(blueprint: Blueprint, panel: BlueprintPanel, result: PanelDataResult, previous?: PreparedPanel | null): PreparedPanel {
  const o = panel.options ?? {};
  const p: PreparedPanel = {
    id: panel.id, title: panelTitle(blueprint, panel), primitive: panel.primitive, state: null, info: '',
    xLabel: o.x_label ?? '', yLabel: o.y_label ?? '', zLabel: o.z_label ?? '',
    xLog: !!o.x_log, yLog: !!o.y_log, xRange: o.x_range ?? null, yRange: o.y_range ?? null, bounds: result.bounds ?? [],
  };
  const name = (binding: string) => bindingName(blueprint, binding);
  if (panel.primitive !== 'ui' && panel.primitive !== 'scene') {
    p.sourceGate = result.source_gate;
    if (p.sourceGate && !p.sourceGate.complete) {
      if (!p.sourceGate.unavailable && previous?.hasCompleteFrame)
        return { ...previous, sourceGate: p.sourceGate };
      return p;
    }
    p.hasCompleteFrame = !result.error && !result.state;
    p.shownStep = p.sourceGate?.step;
  }
  if (result.error) {
    p.state = stateForError(result.error.code, result.error.where ? sourceOrigin(blueprint, result.error.where) : result.error.code);
    return p;
  }
  if (result.state) {
    // A state names the source's catalog id rather than the blueprint's own id.
    const det = result.state.detail;
    const isSource = !det.includes('.') && (blueprint.source ?? []).some((s) => s.id === det);
    p.state = { label: result.state.kind === 'empty' ? 'No data' : 'Mismatched data', detail: isSource ? sourceOrigin(blueprint, det) : det };
    return p;
  }
  const data = result.data;
  if (!data) {
    p.state = { label: 'No data', detail: panel.id };
    return p;
  }
  switch (panel.primitive) {
    case 'series': {
      const d = data as SeriesData;
      const xName = d.x_name;
      // The app's name of each line: a column by its column, a tensor (a live
      // or window source) by its source's name, with the row of a matrix.
      const lines = d.lines.map((l) => ({
        name: l.name,
        x: decodeArray(l.x) as Float64Array, y: decodeArray(l.y) as Float64Array,
      }));
      p.series = { lines, xName };
      if (!p.xLabel) p.xLabel = xName;
      if (!p.yLabel && lines.length === 1) p.yLabel = lines[0].name;
      const last = d.lines.length === 1 ? d.lines[0].last : null;
      p.info = last !== null ? `${withCommas(d.steps)} steps  last ${fmt4(last)}` : `${withCommas(d.steps)} steps  ${lines.length} lines`;
      break;
    }
    case 'heatmap': {
      const d = data as HeatmapData;
      const [rows, cols] = d.values.shape;
      const values = decodeArray(d.values) as Float32Array;
      let lo = Infinity, hi = -Infinity;
      for (const x of values) {
        if (!Number.isFinite(x)) continue;
        if (x < lo) lo = x;
        if (x > hi) hi = x;
      }
      if (o.range) [lo, hi] = o.range;
      [lo, hi] = settle(lo, hi);
      const colormap = cmapName(o.colormap, 'viridis');
      const rgba = new Uint8ClampedArray(rows * cols * 4);
      mapValues(values, f32(lo), f32(hi), lut(colormap), rgba);
      p.grid = { rows, cols, sourceRows: d.source_rows, sourceCols: d.source_cols, strideR: d.stride_rows, strideC: d.stride_cols,
        rgba, values, vmin: f32(lo), vmax: f32(hi), colormap, channels: 1 };
      p.info = `${d.source_rows}×${d.source_cols}  ${fmt4(lo)} … ${fmt4(hi)}`;
      break;
    }
    case 'image': {
      const d = data as ImageData;
      const [rows, cols, k] = d.values.shape;
      const values = decodeArray(d.values) as Float32Array;
      let [lo, hi] = o.range ?? [0, d.float ? 1 : 255];
      const rgba = new Uint8ClampedArray(rows * cols * 4).fill(255);
      let colormap = '';
      if (k === 1) {
        colormap = cmapName(o.colormap, 'greys');
        mapValues(values, f32(lo), f32(hi), lut(colormap), rgba);
      } else {
        const span = hi - lo;
        for (let i = 0; i < rows * cols; i++)
          for (let c = 0; c < k; c++) {
            const x = values[i * k + c];
            let u = span !== 0 && Number.isFinite(x) ? (x - lo) / span : 0;
            u = Math.min(1, Math.max(0, u));
            rgba[i * 4 + c] = Math.trunc(u * 255 + 0.5);
          }
      }
      p.grid = { rows, cols, sourceRows: d.source_rows, sourceCols: d.source_cols, strideR: d.stride, strideC: d.stride,
        rgba, values: k === 1 ? values : null, vmin: f32(lo), vmax: f32(hi), colormap, channels: k };
      p.info = `${d.source_rows}×${d.source_cols} ${k === 1 ? 'grey' : k === 3 ? 'RGB' : 'RGBA'}`;
      break;
    }
    case 'points': {
      const d = data as PointsData;
      const b = panel.bind ?? {};
      const one = (slot: string) => {
        const v = b[slot];
        return v === undefined ? '' : Array.isArray(v) ? v[0] : v;
      };
      if (one('positions')) {
        if (!p.xLabel) p.xLabel = 'x';
        if (!p.yLabel) p.yLabel = 'y';
        if (d.three_d && !p.zLabel) p.zLabel = 'z';
      } else {
        if (!p.xLabel) p.xLabel = name(one('x'));
        if (!p.yLabel) p.yLabel = name(one('y'));
        if (one('z') && !p.zLabel) p.zLabel = name(one('z'));
      }
      const x = decodeArray(d.x) as Float32Array, y = decodeArray(d.y) as Float32Array;
      const z = d.z ? (decodeArray(d.z) as Float32Array) : null;
      const color = d.color ? (decodeArray(d.color) as Float32Array) : null;
      const size = d.size ? (decodeArray(d.size) as Float32Array) : null;
      const colormap = cmapName(o.colormap, 'viridis');
      const pts: PreparedPoints = { threeD: d.three_d, x, y, z, rgba: null, scale: null, cmin: 0, cmax: 1, colormap,
        classes: [], colorName: one('color') ? name(one('color')) : '', total: d.total };
      if (color) {
        const classes = classLabels(color, d.color_integer);
        let lo = Infinity, hi = -Infinity;
        for (const c of color) if (Number.isFinite(c)) { lo = Math.min(lo, c); hi = Math.max(hi, c); }
        [pts.cmin, pts.cmax] = settle(lo, hi).map(f32) as [number, number];
        pts.rgba = new Uint8ClampedArray(color.length * 4);
        if (classes) {
          pts.classes = classes;
          for (let i = 0; i < color.length; i++) {
            const rgb = classRgb(Number.isFinite(color[i]) ? Math.trunc(color[i]) : 0);
            pts.rgba.set([rgb[0], rgb[1], rgb[2], 255], i * 4);
          }
        } else {
          const table = lut(colormap), span = f32(pts.cmax - pts.cmin);
          for (let i = 0; i < color.length; i++) {
            const c = color[i];
            const t = Number.isFinite(c) && span !== 0 ? Math.min(1, Math.max(0, f32(f32(c - pts.cmin) / span))) : 0;
            const k = Math.trunc(f32(f32(t * 255) + 0.5)) * 4;
            pts.rgba.set([table[k], table[k + 1], table[k + 2], 255], i * 4);
          }
        }
      }
      if (size) {
        let lo = Infinity, hi = -Infinity;
        for (const s of size) if (Number.isFinite(s)) { lo = Math.min(lo, s); hi = Math.max(hi, s); }
        const [smin, smax] = settle(lo, hi);
        const span = f32(smax - smin);
        pts.scale = new Float32Array(size.length);
        for (let i = 0; i < size.length; i++) {
          const t = Number.isFinite(size[i]) && span !== 0 ? Math.min(1, Math.max(0, (size[i] - smin) / span)) : 0;
          pts.scale[i] = 0.5 + 1.5 * t;
        }
      }
      p.points = pts;
      p.info = `${withCommas(d.total)} points  ${d.three_d ? 3 : 2}-D${pts.classes.length ? `  ${pts.classes.length} classes` : ''}`;
      break;
    }
    case 'histogram': {
      const d = data as HistogramData;
      p.histogram = { counts: d.counts, lo: d.lo, hi: d.hi };
      const v = panel.bind?.values;
      if (!p.xLabel) p.xLabel = name(Array.isArray(v) ? v[0] : v ?? '');
      if (!p.yLabel) p.yLabel = 'count';
      p.info = `${d.counts.length} bins  ${fmt4(d.lo)} … ${fmt4(d.hi)}  n ${fmt4(d.total)}`;
      break;
    }
    case 'table': {
      const d = data as TableData;
      const columns = d.columns.map((c) => c.name);
      const numeric = d.columns.map((c) => numericType(c.type));
      const formats = d.columns.map((_, c) => (numeric[c] ? columnFormat(d.rows.map((r) => r[c] ?? null)) : null));
      const cells = d.rows.map((row) => columns.map((_, c) => {
        const cell = row[c] ?? null;
        const f = formats[c];
        return f && typeof cell === 'number' && Number.isFinite(cell) ? f(cell) : cellText(cell);
      }));
      p.table = { columns, numeric, cells };
      if (!columns.length) {
        p.state = { label: 'No data', detail: panel.id };
        break;
      }
      const shown = d.rows.length, total = d.total_rows;
      p.info = shown < total ? `${withCommas(shown)} of ${withCommas(total)}${d.truncated ? '+' : ''} rows`
        : `${withCommas(total)}${d.truncated ? '+' : ''} rows`;
      break;
    }
    case 'text': {
      const d = data as TextData;
      const v = d.value ?? null;
      let value = '';
      if (v !== null) {
        if (typeof v === 'number') value = fmt4(v);
        else if (typeof v === 'boolean') value = fmt4(v ? 1 : 0);
        else if (typeof v === 'string') value = v;
        else if (typeof v === 'object' && Array.isArray((v as { shape?: unknown }).shape)) {
          value = `[${(v as { shape: unknown[] }).shape.join(', ')}]`;
        }
      }
      const bound = typeof o.format === 'string';
      const hasBoundValue = panel.bind?.value !== undefined;
      const fieldSpecs: Record<string, BoundFieldSpec> = o.fields && typeof o.fields === 'object' ? o.fields : {};
      const serverFields: Record<string, unknown> = d.fields && typeof d.fields === 'object' ? d.fields : {};
      const stateDefaults: Record<string, unknown> = {};
      for (const st of blueprint.state ?? []) stateDefaults[st.id] = stateInitialValue(st);
      const controlStates: Record<string, string> = {};
      for (const ctl of blueprint.control ?? []) {
        if (ctl.bind?.startsWith('state:')) controlStates[ctl.id] = ctl.bind.slice(6);
      }
      let parsedFormat: ParsedBoundText | null = null;
      if (bound) {
        const fieldNames = new Set<string>(Object.keys(fieldSpecs));
        if (hasBoundValue) fieldNames.add('value');
        parsedFormat = parseBoundText(o.format!, fieldNames);
      }
      p.text = {
        text: o.text ?? '',
        value,
        hasValue: v !== null,
        bound,
        hasBoundValue,
        rawValue: v,
        serverFields,
        parsedFormat,
        fieldSpecs,
        stateDefaults,
        controlStates,
      };
      break;
    }
    case 'scene': {
      // The programs draw in the page's WebAssembly views; a live scene comes
      // over the stream, which the viewer token does not open.
      const d = data as SceneData;
      p.programs = Array.isArray(d.programs) ? d.programs : [];
      p.scene = d.scene ?? null;
      if (!p.programs.length)
        p.state = d.scene ? { label: 'Live scene', detail: `${d.scene} shows in the app` } : { label: 'No programs', detail: panel.id };
      break;
    }
    case 'ui': {
      const d = data as UiPiecePayload;
      p.uiPiece = {
        ui_piece: d.ui_piece ?? null,
        bound_sources: d.bound_sources,
        states: d.states && typeof d.states === 'object' ? d.states : {},
        series: d.series && typeof d.series === 'object' ? d.series : {},
        step: typeof d.step === 'number' ? d.step : null,
      };
      if (!p.uiPiece.ui_piece) {
        p.state = { label: 'No UI piece', detail: '' };
      }
      break;
    }
  }
  return p;
}

