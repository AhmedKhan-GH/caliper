// The canonical JSON form of a blueprint (design/blueprint-format.md, Canonical JSON),
// as far as the blueprint page reads it, and the result of the panel.data command
// (src/builder/include/caliper_builder/session/panel_data.h).

import type { BlueprintColormapName } from '../render/colormaps.gen.js';

export type Primitive = 'series' | 'heatmap' | 'points' | 'histogram' | 'table' | 'image' | 'text' | 'scene' | 'ui';

/**
 * A layout node: a panel or control id, a leaf table { panel, min } (min in
 * characters and lines of the UI face), a split or tabs.
 */
export type LayoutNode = string | LeafNode | SplitNode | TabsNode;
export interface LeafNode { panel: string; min?: [number, number] }
export interface SplitNode { split: 'horizontal' | 'vertical'; ratio?: number; shares?: number[]; children: LayoutNode[]; title?: string }
export interface TabsNode { tabs: LayoutNode[]; title?: string }

/** The kinds of control (design/instruments.md, Control Table). */
export type ControlKind = 'slider' | 'button' | 'transport';

export interface BlueprintControl {
  id: string;
  kind: ControlKind;
  title?: string;
  closable?: boolean;
  bind?: string;
  options?: Record<string, unknown>;
}

export interface BlueprintSource { id: string; catalog?: string; sql?: string; from?: string }

export type StateType = 'number' | 'integer' | 'boolean' | 'text' | 'range' | 'list';

export interface BlueprintStateVar {
  id: string;
  title?: string;
  type: StateType;
  default?: unknown;
  min?: number;
  max?: number;
  choices?: unknown[];
}

export interface BlueprintReference {
  state?: string;
  selection?: string;
  control?: string;
  field?: string;
  entity?: string;
  default?: unknown;
}

export type BoundFieldSpec = string | BlueprintReference;

export interface BlueprintOptions {
  x_label?: string; y_label?: string; z_label?: string;
  x_range?: [number, number]; y_range?: [number, number]; range?: [number, number];
  x_log?: boolean; y_log?: boolean;
  colormap?: BlueprintColormapName;
  bins?: number; columns?: string[]; text?: string;
  format?: string;
  fields?: Record<string, BoundFieldSpec>;
  select?: { state: string; field: string; entity?: string };
}

export interface BlueprintPanel {
  id: string;
  primitive: Primitive;
  title?: string;
  closable?: boolean;
  bind?: Record<string, string | string[]>;
  options?: BlueprintOptions;
}

export interface BlueprintProgram {
  id: string;
  panel?: string;
  title?: string;
  piece?: { name: string; version: number; from: string; hash?: string };
  bind?: Record<string, string>;
  params?: Record<string, number | BlueprintReference>;
}

export interface Blueprint {
  caliper_blueprint: number;
  instrument?: { title?: string; description?: string; layout_locked?: boolean };
  source?: BlueprintSource[];
  panel?: BlueprintPanel[];
  control?: BlueprintControl[];
  state?: BlueprintStateVar[];
  program?: BlueprintProgram[];
  layout?: LayoutNode;
}

/** {"dtype", "shape", "base64"}: little-endian numbers. */
export interface WireArray { dtype: 'f32' | 'f64'; shape: number[]; base64: string }

export interface SeriesLineData {
  /** The binding, and the name the line draws under, as the app names it (blueprint_prepare.cpp, slot_name). */
  binding: string; name: string; row: number | null; count: number; last: number | null; x: WireArray; y: WireArray;
}
export interface SeriesData { x_index: boolean; x_name: string; steps: number; lines: SeriesLineData[] }
export interface HeatmapData {
  source_rows: number; source_cols: number; stride_rows: number; stride_cols: number; values: WireArray;
}
export interface ImageData {
  source_rows: number; source_cols: number; stride: number; channels: number; float: boolean; values: WireArray;
}
export interface PointsData {
  three_d: boolean; total: number; stride: number; x: WireArray; y: WireArray; z: WireArray | null;
  color: WireArray | null; color_integer: boolean; size: WireArray | null;
}
export interface HistogramData { lo: number; hi: number; total: number; outside: number; counts: number[] }
export type Cell = number | string | boolean | null;
export interface TableData {
  columns: { name: string; type: string }[]; rows: Cell[][]; total_rows: number; truncated: boolean;
}
export type TextValue = Cell | { shape: number[] };
export interface TextData { value: TextValue; fields?: Record<string, unknown> }
/** Cursor metadata and kept step range from StepHistory (panel.data for scene and ui panels). */
export interface CursorInfo {
  step: number;
  first: number;
  latest: number;
  live: boolean;
  playing: boolean;
  speed: number;
  has_history: boolean;
  steps: number[];
}

/** A scene panel: its live scene's name, and the instances of pieces it draws (programs.ts, ViewerProgram). */
export interface SceneData {
  scene: string | null;
  programs?: import('./programs.js').ViewerProgram[];
  cursor_info?: CursorInfo;
}

export interface UiPieceRef {
  name: string;
  version: number;
  from: string;
  hash?: string;
}

export interface UiPieceError {
  code: string;
  message: string;
  line?: number;
  column?: number;
}

export interface UiPieceTensorSlot {
  shape: number[];
  dtype: string;
  values: WireArray | number[];
  truncated?: boolean;
}

export interface UiPieceTableSlot {
  columns: string[];
  rows: Cell[][];
  total_rows: number;
  truncated?: boolean;
}

export interface UiPieceResourceSlot {
  step: number;
  count: number;
  stride: number;
  width: number;
  height: number;
  fields: string[];
  values: unknown[];
  truncated?: boolean;
}

export interface UiPiecePick {
  entity?: string;
  index?: number | number[];
  row_id?: number;
  row?: number;
  column?: number;
  x?: number;
  y?: number;
  z?: number;
  value?: number;
  step?: number;
  annotation?: string;
  program?: string;
  item?: number;
  fields?: Record<string, number>;
}

export interface UiPieceDescriptor {
  id: string;
  title: string | null;
  piece: UiPieceRef;
  state: 'ready' | 'review' | 'refused';
  error: UiPieceError | null;
  frame_ms?: number;
  params?: Record<string, number>;
  source: string;
  /** Compiled WebAssembly modules of the piece, fetched by hash (docs: Compiled Modules). */
  modules?: UiPieceModule[];
  resources?: Record<string, UiPieceResourceSlot>;
  selections?: Record<string, UiPiecePick>;
}

export interface UiPieceModule {
  name: string;
  /** SHA-256 hex of the module bytes; the page fetches them once from blueprint-module/<hash>.wasm. */
  hash: string;
}

export interface UiPieceSeriesSlot {
  x: WireArray;
  y: WireArray;
}

/** Readiness and snapshot step of one declared source. */
export interface BoundSource {
  source: string;
  slot: string;
  state: 'ready' | 'pending' | 'unavailable';
  step: number | null;
  on_demand?: boolean;
  no_history?: boolean;
}

/** A UI panel: its piece, state values, sources, draw programs, and active step. */
export interface UiPiecePayload {
  raw_sources?: Record<string, unknown>;
  bound_sources?: BoundSource[];
  ui_piece: UiPieceDescriptor | null;
  programs?: import('./programs.js').ViewerProgram[];
  /** The state word of run.state while a script is attached; absent when none is. */
  run_state?: string;
  states?: Record<string, unknown>;
  series?: Record<string, UiPieceSeriesSlot>;
  tensors?: Record<string, UiPieceTensorSlot>;
  tables?: Record<string, UiPieceTableSlot>;
  step?: number | null;
  cursor_info?: CursorInfo;
}

export interface ProgressPanelState {
  state: string;
  stage: string;
  label: string;
  done: number | null;
  total: number | null;
  error: string | null;
}

export interface RunProgress {
  state: string;
  stage: string;
  label: string;
  done: number | null;
  total: number | null;
  started_at: number | null;
  elapsed_s: number;
  error: string | null;
  panels?: Record<string, ProgressPanelState>;
}

export interface SourceGate {
  ready: number;
  total: number;
  complete: boolean;
  unavailable: boolean;
  step: number | null;
  title: string;
  detail: string;
}

export interface PanelDataResult {
  source_gate?: SourceGate;
  panel: string;
  primitive: string;
  version: string;
  unchanged: boolean;
  error: { code: string; message: string; where: string } | null;
  state: { kind: 'empty' | 'mismatch'; detail: string } | null;
  bounds: string[];
  data: SeriesData | HeatmapData | ImageData | PointsData | HistogramData | TableData | TextData | SceneData | UiPiecePayload | null;
}

/** Decodes a wire array into a Float32Array or Float64Array. */
export function decodeArray(a: WireArray): Float32Array | Float64Array {
  const bin = atob(a.base64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return a.dtype === 'f64' ? new Float64Array(bytes.buffer, 0, bytes.length >> 3) : new Float32Array(bytes.buffer, 0, bytes.length >> 2);
}
