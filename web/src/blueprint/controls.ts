// The controls of a blueprint in the browser's blueprint page, as the app's blueprint
// runtime draws them (src/host/blueprint_runtime/blueprint_controls.cpp): one row, its
// title on the left in the secondary colour and its widget on the right, one
// frame high in the middle of the row, on the panel ground.
//
// The page reads each control's state from panel.data and never changes it:
// every control acts on the run (param:, action:, run:pause) or on the app's
// values (value, state:, the cursor), which the viewer origin may not change
// (design/command-layer.md, Origins). So each control shows its state with the
// look of a disabled widget, and a hover shows why.

import type { Rect } from './layout.js';
import { COL, SIZE, fill, fitText, text, textWidth } from './look.js';
import { formatElapsedSeconds } from './draw.js';
import type { RunProgress } from './types.js';

/** panel.data's `data` for a control (panel_data.h, control_data_result). */
export interface ControlData {
  id: string;
  kind: string;
  title: string;
  bind: string;
  value: unknown;
  text: string;
  enabled: boolean;
  why: string;
  min?: number;
  max?: number;
  choices?: { value: unknown; label: string | null }[];
  progress?: RunProgress | null;
}

export function progressElapsedSeconds(prog: RunProgress | null | undefined, nowEpochS = Date.now() / 1000): number | null {
  if (!prog) return null;
  if (!prog.state || prog.state === 'ready' || prog.state === 'idle') return null;
  let elapsed = typeof prog.elapsed_s === 'number' && Number.isFinite(prog.elapsed_s) && prog.elapsed_s >= 0 ? prog.elapsed_s : -1;
  if (prog.state !== 'error' && typeof prog.started_at === 'number' && Number.isFinite(prog.started_at) && nowEpochS >= prog.started_at) {
    const wall = nowEpochS - prog.started_at;
    if (wall < 86400) elapsed = Math.max(elapsed, wall);
  }
  return elapsed >= 0 ? elapsed : null;
}

export function formatProgressStatus(prog: RunProgress | null | undefined, nowEpochS = Date.now() / 1000): string {
  if (!prog || !prog.state || prog.state === 'ready' || prog.state === 'idle') return '';
  if (prog.state === 'error') return prog.error || prog.label || 'Error';
  const label = prog.label || prog.state;
  const elapsed = progressElapsedSeconds(prog, nowEpochS);
  const dur = elapsed !== null ? formatElapsedSeconds(elapsed) : '';
  return dur ? `${label}  ·  ${dur}` : label;
}

/** The app's frame: the UI face at 15 px with a frame padding of 4 (sternbild_theme.cpp, kFramePadding). */
const FRAME_H = SIZE.ui + 2 * 4;
/** ImGui's style.DisabledAlpha in the house style. */
const DISABLED_ALPHA = 0.56;

/** The height of a control's row (blueprint_control_height): two lines of the UI face. */
export const controlHeight = (): number => Math.round(SIZE.ui * 2);

interface Row { title: Rect; widget: Rect }

/** row_of: the title's part, then the widget's, one frame high, centred in the row. */
function rowOf(ctx: CanvasRenderingContext2D, rect: Rect, title: string, withTitle: boolean): Row {
  const pad = 6;
  const y = Math.round(rect.y + Math.max(0, (rect.h - FRAME_H) * 0.5));
  let x = rect.x + pad;
  let t: Rect = { x, y, w: 0, h: FRAME_H };
  if (withTitle) {
    const want = textWidth(ctx, 'ui', SIZE.ui, title) + 2 * pad;
    const w = Math.min(want, Math.max(0, rect.w * 0.35));
    t = { x, y, w, h: FRAME_H };
    x += w;
  }
  return { title: t, widget: { x, y, w: Math.max(1, rect.x + rect.w - pad - x), h: FRAME_H } };
}

/** An ImGui frame: the plate with the house's 1 px border. */
function frame(ctx: CanvasRenderingContext2D, r: Rect, color: string = COL.plate): void {
  fill(ctx, r.x, r.y, r.w, r.h, color);
  ctx.strokeStyle = COL.ruleFaint;
  ctx.lineWidth = 1;
  ctx.strokeRect(r.x + 0.5, r.y + 0.5, r.w - 1, r.h - 1);
}

/** Text centred in a rectangle, cut to fit. */
function centred(ctx: CanvasRenderingContext2D, r: Rect, s: string, color: string): void {
  const shown = fitText(ctx, 'ui', SIZE.ui, s, r.w - 8);
  const w = textWidth(ctx, 'ui', SIZE.ui, shown);
  text(ctx, 'ui', SIZE.ui, r.x + (r.w - w) / 2, r.y + (r.h - SIZE.ui) / 2, color, shown);
}

const num = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null);
const label = (v: unknown): string =>
  v === null || v === undefined ? '' : typeof v === 'number' ? String(Math.round(v * 1e6) / 1e6) : typeof v === 'string' ? v : JSON.stringify(v);

/** One control in its row, from its panel.data, or its title alone before the data comes. */
export function drawControl(ctx: CanvasRenderingContext2D, d: ControlData | null, title: string, kind: string, rect: Rect,
                            _liveProgress?: RunProgress | null): void {
  fill(ctx, rect.x, rect.y, rect.w, rect.h, COL.ground);
  const button = kind === 'button';
  const row = rowOf(ctx, rect, title, !button);
  ctx.save();
  ctx.beginPath();
  ctx.rect(rect.x, rect.y, rect.w, rect.h);
  ctx.clip();
  if (!button && row.title.w > 0) {
    const shown = fitText(ctx, 'ui', SIZE.ui, title, Math.max(0, row.title.w - 6));
    text(ctx, 'ui', SIZE.ui, row.title.x, row.title.y + (row.title.h - SIZE.ui) / 2, COL.secondary, shown);
  }
  if (d) {
    const enabled = d.enabled;
    const w = row.widget;
    ctx.globalAlpha = enabled ? 1 : DISABLED_ALPHA;
    if (kind === 'button') {
      frame(ctx, w);
      centred(ctx, w, d.text || title, COL.text);
    } else if (kind === 'slider') {
      frame(ctx, w);
      const lo = num(d.min) ?? 0, hi = num(d.max) ?? 1;
      const at = (v: number) => w.x + 2 + Math.max(0, Math.min(1, hi > lo ? (v - lo) / (hi - lo) : 0)) * (w.w - 4 - 8);
      const v = num(d.value);
      if (v !== null) fill(ctx, at(v), w.y + 2, 8, w.h - 4, COL.accent);
      centred(ctx, w, v === null ? '' : label(v), COL.text);
    } else if (kind === 'transport') {
      const v = d.value as { step?: number; live?: boolean } | null;
      const s = v && typeof v.step === 'number' ? `step ${v.step}${v.live ? '  live' : ''}` : '';
      text(ctx, 'ui', SIZE.ui, w.x, w.y + (w.h - SIZE.ui) / 2, COL.text, s);
    }
    ctx.globalAlpha = 1;
  }
  ctx.restore();
}
