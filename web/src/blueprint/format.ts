// How the native blueprint runtime writes numbers, in TypeScript: blueprint_fmt4 for
// headers and values, printf's %g for ImPlot's tick labels, thousands
// separators, and a table's one format per numeric column
// (src/host/blueprint_runtime/blueprint_prepare.cpp).

import type { Cell } from './types.js';

/** Strips the zeros a fixed or exponent mantissa ends with, and a bare point. */
function stripZeros(m: string): string {
  if (!m.includes('.')) return m;
  return m.replace(/0+$/, '').replace(/\.$/, '');
}

/** Four significant digits, as the live views' headers write numbers (blueprint_fmt4). */
export function fmt4(v: number): string {
  if (!Number.isFinite(v)) return Number.isNaN(v) ? 'NaN' : v > 0 ? 'inf' : '-inf';
  if (v === 0) return '0';
  const a = Math.abs(v);
  if (a >= 1e5 || a < 1e-3) {
    const [mant, ex] = v.toExponential(3).split('e');
    const n = parseInt(ex, 10);
    return `${stripZeros(mant)}e${n < 0 ? '-' : ''}${Math.abs(n)}`;
  }
  return String(Number(v.toPrecision(4)));
}

/** printf("%.<p>g"). */
export function fmtG(v: number, p = 6): string {
  if (!Number.isFinite(v)) return Number.isNaN(v) ? 'nan' : v > 0 ? 'inf' : '-inf';
  if (v === 0) return Object.is(v, -0) ? '-0' : '0';
  const [mant, ex] = v.toExponential(p - 1).split('e');
  const x = parseInt(ex, 10);
  if (x < -4 || x >= p) {
    const e = Math.abs(x);
    return `${stripZeros(mant)}e${x < 0 ? '-' : '+'}${e < 10 ? '0' : ''}${e}`;
  }
  return stripZeros(v.toFixed(Math.max(0, p - 1 - x)));
}

/** printf("%.<d>e"): a mantissa and a signed exponent of at least two digits. */
export function fmtE(v: number, d: number): string {
  const [mant, ex] = v.toExponential(d).split('e');
  const x = parseInt(ex, 10), e = Math.abs(x);
  return `${mant}e${x < 0 ? '-' : '+'}${e < 10 ? '0' : ''}${e}`;
}

export function withCommas(n: number): string {
  return Math.trunc(n).toString().replace(/\B(?=(\d{3})+(?!\d))/g, ',');
}

const NUMERIC = ['TINYINT', 'SMALLINT', 'INTEGER', 'BIGINT', 'HUGEINT', 'UTINYINT', 'USMALLINT', 'UINTEGER', 'UBIGINT',
  'UHUGEINT', 'FLOAT', 'DOUBLE', 'REAL', 'DECIMAL', 'BOOLEAN', 'INT', 'FLOAT4', 'FLOAT8'];

/** A DuckDB type of numbers (numeric_type): its figures are right-aligned. */
export const numericType = (t: string): boolean => NUMERIC.some((n) => t.startsWith(n));

/** A cell as table text: integers in full, other numbers in six significant digits, strings as they are, nothing for null. */
export function cellText(c: Cell): string {
  if (c === null) return '';
  if (typeof c === 'boolean') return c ? 'true' : 'false';
  if (typeof c === 'number') {
    if (Number.isFinite(c) && Number.isInteger(c) && Math.abs(c) < 1e15) return c.toFixed(0);
    return fmtG(c, 6);
  }
  return c.replace(/[\u0000-\u001f]/g, ' ');
}

/**
 * The one format of each numeric column, so its figures line up: whole numbers
 * in full, otherwise the decimals that give the largest value five significant
 * digits, and an exponent beyond 1e9 or below 1e-6.
 */
export function columnFormat(values: Cell[]): (v: number) => string {
  let integral = true, big = 0;
  for (const c of values) {
    if (typeof c !== 'number' || !Number.isFinite(c)) continue;
    if (!Number.isInteger(c)) integral = false;
    big = Math.max(big, Math.abs(c));
  }
  if (integral && big < 1e15) return (v) => v.toFixed(0);
  if (big >= 1e9 || (big > 0 && big < 1e-6)) return (v) => fmtE(v, 4);
  const d = big > 0 ? Math.min(8, Math.max(0, 4 - Math.floor(Math.log10(big)))) : 4;
  return (v) => v.toFixed(d);
}

// ---- Bound text formatting (src/builder/text/bound_text.cpp) --------------------

export type BoundFieldType = 'd' | 'f' | 'e' | 'g' | '%' | 's' | 'k';

export interface BoundFieldFormat {
  name: string;
  grouping: boolean;
  precision: number;
  type: BoundFieldType;
}

export interface ParsedBoundText {
  parts: string[];
  fieldsAt: number[];
  fields: BoundFieldFormat[];
}

const MAX_FORMAT_CHARS = 1024;
const MAX_FIELDS = 16;
const MAX_OUTPUT_CHARS = 1024;
const MAX_PRECISION = 20;
const DASH = '\u2013';
const ELLIPSIS = '\u2026';
const SI_PREFIXES = ['y', 'z', 'a', 'f', 'p', 'n', '\u00b5', 'm', '', 'k', 'M', 'G', 'T', 'P', 'E', 'Z', 'Y'] as const;

function codePointCount(s: string): number {
  let n = 0;
  for (const _ of s) n++;
  return n;
}

function parseSpec(spec: string, f: BoundFieldFormat): boolean {
  if (!spec.length) return false;
  let i = 0;
  const readDigits = (): number | null => {
    const start = i;
    let v = 0;
    while (i < spec.length && spec[i] >= '0' && spec[i] <= '9' && i - start < 3) {
      v = v * 10 + (spec.charCodeAt(i++) - 48);
    }
    if (i === start || (i < spec.length && spec[i] >= '0' && spec[i] <= '9')) return null;
    return v <= MAX_PRECISION ? v : null;
  };
  if (spec.startsWith('si')) {
    f.type = 'k';
    i = 2;
    if (i < spec.length && spec[i] === '.') {
      i++;
      const p = readDigits();
      if (p === null || p < 1) return false;
      f.precision = p;
    }
    return i === spec.length;
  }
  if (spec[i] === ',') {
    f.grouping = true;
    i++;
  }
  if (i < spec.length && spec[i] === '.') {
    i++;
    const p = readDigits();
    if (p === null) return false;
    f.precision = p;
  }
  if (i + 1 !== spec.length) return false;
  const t = spec[i];
  if (t !== 'd' && t !== 'f' && t !== 'e' && t !== 'g' && t !== '%' && t !== 's') return false;
  if (t === 'd' && f.precision >= 0) return false;
  if (t === 's' && (f.precision >= 0 || f.grouping)) return false;
  f.type = t;
  return true;
}

/** Parses a bound-text format string against known field names, returning null on invalid grammar or unknown fields. */
export function parseBoundText(format: string, fieldNames: Iterable<string>): ParsedBoundText | null {
  if (codePointCount(format) > MAX_FORMAT_CHARS) return null;
  const known = new Set(fieldNames);
  const parts: string[] = [];
  const fieldsAt: number[] = [];
  const fields: BoundFieldFormat[] = [];
  let literal = '';
  const flush = () => {
    if (!literal.length) return;
    parts.push(literal);
    fieldsAt.push(-1);
    literal = '';
  };
  for (let i = 0; i < format.length;) {
    const c = format[i];
    if (c === '}') {
      if (i + 1 < format.length && format[i + 1] === '}') {
        literal += '}';
        i += 2;
        continue;
      }
      return null;
    }
    if (c !== '{') {
      literal += c;
      i++;
      continue;
    }
    if (i + 1 < format.length && format[i + 1] === '{') {
      literal += '{';
      i += 2;
      continue;
    }
    let close = -1;
    for (let j = i + 1; j < format.length; j++) {
      if (format[j] === '{' || format[j] === '}') {
        close = j;
        break;
      }
    }
    if (close < 0 || format[close] === '{') return null;
    const body = format.slice(i + 1, close);
    const colon = body.indexOf(':');
    const name = colon < 0 ? body : body.slice(0, colon);
    if (!name.length || !known.has(name)) return null;
    const f: BoundFieldFormat = { name, grouping: false, precision: -1, type: 's' };
    if (colon >= 0 && !parseSpec(body.slice(colon + 1), f)) return null;
    if (fields.length === MAX_FIELDS) return null;
    flush();
    parts.push('');
    fieldsAt.push(fields.length);
    fields.push(f);
    i = close + 1;
  }
  flush();
  return { parts, fieldsAt, fields };
}

function groupDigits(s: string): string {
  const start = s.length > 0 && (s[0] === '-' || s[0] === '+') ? 1 : 0;
  let end = start;
  while (end < s.length && s[end] >= '0' && s[end] <= '9') end++;
  const len = end - start;
  if (len <= 3) return s;
  let out = s.slice(0, start);
  for (let k = 0; k < len; k++) {
    if (k > 0 && (len - k) % 3 === 0) out += ',';
    out += s[start + k];
  }
  return out + s.slice(end);
}

function nonFinite(v: number): string {
  return Number.isNaN(v) ? 'nan' : v < 0 ? '-inf' : 'inf';
}

function siNumber(v: number, sig: number): string {
  if (v === 0) return '0';
  const a = Math.abs(v);
  let e3 = Math.floor(Math.log10(a) / 3) * 3;
  for (let pass = 0; pass < 2; pass++) {
    e3 = Math.max(-24, Math.min(24, e3));
    const scaled = a / 10 ** e3;
    const lead = scaled >= 1 ? Math.floor(Math.log10(scaled)) + 1 : 1;
    const decimals = Math.max(0, sig - lead);
    const text = scaled.toFixed(decimals);
    if (pass === 0 && e3 < 24 && Number.parseFloat(text) >= 1000) {
      e3 += 3;
      continue;
    }
    return `${v < 0 ? '-' : ''}${text}${SI_PREFIXES[(e3 + 24) / 3]}`;
  }
  return '?';
}

function plainNumber(v: number): string {
  if (!Number.isFinite(v)) return nonFinite(v);
  if (Number.isInteger(v) && Math.abs(v) < 1e15) return (v === 0 ? 0 : v).toFixed(0);
  return fmtG(v, 6);
}

function formatNumber(f: BoundFieldFormat, v: number): string {
  if (!Number.isFinite(v)) return nonFinite(v);
  let s: string;
  switch (f.type) {
    case 'd': {
      const r = v < 0 ? -Math.round(-v) : Math.round(v);
      s = (r === 0 ? 0 : r).toFixed(0);
      break;
    }
    case 'f': s = v.toFixed(f.precision < 0 ? 6 : f.precision); break;
    case 'e': s = fmtE(v, f.precision < 0 ? 6 : f.precision); break;
    case 'g': s = fmtG(v, (f.precision < 0 ? 6 : f.precision) || 1); break;
    case '%': s = `${(v * 100).toFixed(f.precision < 0 ? 6 : f.precision)}%`; break;
    case 'k': return siNumber(v, f.precision < 0 ? 3 : f.precision);
    default: return plainNumber(v);
  }
  if (f.grouping && !s.includes('e')) s = groupDigits(s);
  return s;
}

function shapeText(shape: unknown[]): string {
  return `[${shape.map((d) => (typeof d === 'number' && Number.isInteger(d) ? String(d) : '?')).join(', ')}]`;
}

function arrayShape(v: unknown[]): number[] {
  const shape: number[] = [];
  let at: unknown = v;
  for (let depth = 0; Array.isArray(at) && depth < 8; depth++) {
    shape.push(at.length);
    if (!at.length) break;
    at = at[0];
  }
  return shape;
}

function formatBoundValue(f: BoundFieldFormat, v: unknown): string {
  if (v === null || v === undefined) return DASH;
  if (Array.isArray(v)) {
    if (v.length === 1) return formatBoundValue(f, v[0]);
    return shapeText(arrayShape(v));
  }
  if (typeof v === 'object') {
    const shape = (v as { shape?: unknown }).shape;
    if (Array.isArray(shape)) return shapeText(shape);
    return '?';
  }
  if (typeof v === 'number') return f.type === 's' ? plainNumber(v) : formatNumber(f, v);
  if (f.type !== 's') {
    if (typeof v === 'string') {
      if (v === 'NaN' || v === 'nan') return nonFinite(NaN);
      if (v === 'inf') return nonFinite(Infinity);
      if (v === '-inf') return nonFinite(-Infinity);
    }
    return '?';
  }
  if (typeof v === 'string') return v;
  if (typeof v === 'boolean') return v ? 'true' : 'false';
  return '?';
}

function limitOutput(s: string): string {
  if (s.length <= MAX_OUTPUT_CHARS) return s;
  const chars = Array.from(s);
  if (chars.length <= MAX_OUTPUT_CHARS) return s;
  return chars.slice(0, MAX_OUTPUT_CHARS - 1).join('') + ELLIPSIS;
}

/** Formats a parsed bound text against a field value map, matching src/builder/text/bound_text.cpp. */
export function formatBoundText(parsed: ParsedBoundText, values: Record<string, unknown>): string {
  let out = '';
  for (let i = 0; i < parsed.parts.length && i < parsed.fieldsAt.length; i++) {
    const k = parsed.fieldsAt[i];
    if (k < 0 || k >= parsed.fields.length) {
      out += parsed.parts[i];
    } else {
      const f = parsed.fields[k];
      const v = Object.prototype.hasOwnProperty.call(values, f.name) ? values[f.name] : null;
      out += formatBoundValue(f, v);
    }
    if (out.length > 8 * MAX_OUTPUT_CHARS) break;
  }
  return limitOutput(out);
}
