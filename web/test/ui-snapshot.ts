import { createHash } from 'node:crypto';
import type { Json } from './blueprint-mock.js';

interface PieceParam {
  name: string;
  type?: 'f32' | 'i32' | 'u32';
  default?: number;
  min?: number;
  max?: number;
}

interface UiPieceOptions {
  program?: string;
  name?: string;
  frameMs?: number;
  params?: PieceParam[];
}

export function stateDeclarations(states: Record<string, string | number | boolean>): Json[] {
  return Object.entries(states).map(([id, value]) => ({
    id,
    type: typeof value === 'string' ? 'text' : typeof value,
    default: value,
  }));
}

/** Declares the slots supplied by a UI fixture's panel snapshot. */
export function bindUiFixtureSlots(blueprint: Json, panelId: string, slots: readonly string[]): void {
  if (!slots.length) return;
  const panel = blueprint.panel.find((entry: Json) => entry.id === panelId);
  if (!panel) throw new Error(`Missing fixture panel ${panelId}`);
  const bindings = panel.bind ??= {};
  const sources = blueprint.source ??= [];
  for (const slot of slots) {
    if (bindings[slot] !== undefined) continue;
    bindings[slot] = slot;
    if (!sources.some((source: Json) => source.id === slot)) sources.push({ id: slot, catalog: `table:${slot}` });
  }
}

/** Adds the source and its content pin to the snapshot blueprint. */
export function attachUiPiece(blueprint: Json, panel: string, source: string, options: UiPieceOptions = {}): Json {
  const name = options.name ?? `${panel}_piece`;
  const id = options.program ?? `${panel}_prog`;
  const body = source.replace(/\r\n?/g, '\n');
  // Match the fields and byte order of canonical_manifest for a fixture's UI piece.
  const manifest = {
    name,
    ...(options.params?.length ? { params: options.params.map((param) => ({
      ...(param.default ? { default: param.default } : {}),
      max: param.max,
      min: param.min,
      name: param.name,
      ...(param.type && param.type !== 'f32' ? { type: param.type } : {}),
    })) } : {}),
    ui: { frame_ms: options.frameMs },
    version: 1,
  };
  const hashInput = `caliper-piece/1\n${JSON.stringify(manifest)}\n--- ui.luau ${Buffer.byteLength(body)}\n${body}`;
  const hash = `sha256:${createHash('sha256').update(hashInput).digest('hex')}`;
  const piece = { ...manifest, files: { ui: body } };
  const pieces = blueprint.piece ??= [];
  const existing = pieces.findIndex((entry: Json) => entry.name === name && entry.version === 1);
  if (existing === -1) pieces.push(piece);
  else pieces[existing] = piece;
  const programs = blueprint.program ??= [];
  const pin = { name, version: 1, from: 'inline', hash };
  const program = programs.find((entry: Json) => entry.id === id);
  if (program) program.piece = pin;
  else programs.push({ id, panel, piece: pin });
  return piece;
}
