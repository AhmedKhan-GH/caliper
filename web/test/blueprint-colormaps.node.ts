import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

import { COLORMAPS } from '../src/protocol/messages.js';
import { colormapLut } from '../src/render/colormap.js';
import { FLAT_POINT, BLUEPRINT_COLORMAP_NAMES, isBlueprintColormapName, blueprintColormapLut } from '../src/render/colormaps.gen.js';
import { CATEGORICAL, HOUSE_PIGMENTS, TOKENS } from '../src/render/palette.gen.js';
import { formatBoundText, parseBoundText } from '../src/blueprint/format.js';
import { lut, preparePanel, resolveBoundText } from '../src/blueprint/prepare.js';
import type { PanelDataResult, Blueprint, BlueprintPanel } from '../src/blueprint/types.js';
import { C } from '../src/views/theme.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(here, '..', '..');
const shared = JSON.parse(fs.readFileSync(path.join(repoRoot, 'scripts', 'shared_colors.json'), 'utf8')) as {
  colormaps: { entries: { id: number; name: string; kind: string; rgba8?: string[] }[] };
  theme: {
    tokens: { name: string; rgb: [number, number, number] }[];
    house_pigments: string[];
    untokenized: { name: string; rgba: [number, number, number, number] }[];
  };
  categorical_palette: [number, number, number][];
};

function encodeF32(values: number[]): string {
  const buf = Buffer.from(new Float32Array(values).buffer);
  return buf.toString('base64');
}

test('live wire COLORMAPS, colormapLut, blueprintColormapLut, and prepare.lut expose all 16 colormaps matching shared_colors.json', () => {
  const wantNames = shared.colormaps.entries.map((e) => e.name);
  assert.deepEqual([...BLUEPRINT_COLORMAP_NAMES], wantNames);
  assert.deepEqual([...COLORMAPS], wantNames);
  assert.equal(isBlueprintColormapName('cividis'), true);
  assert.equal(isBlueprintColormapName('berlin'), true);
  assert.equal(isBlueprintColormapName('jet'), false);

  for (const entry of shared.colormaps.entries) {
    const name = entry.name as (typeof BLUEPRINT_COLORMAP_NAMES)[number];
    const a = blueprintColormapLut(name);
    const b = lut(entry.name);
    const c = colormapLut(name);
    assert.equal(a.length, 1024, entry.name);
    assert.deepEqual(b, a, entry.name);
    assert.deepEqual(c, a, `live ${entry.name}`);
    if (entry.kind === 'lut256' && entry.rgba8) {
      for (let i = 0; i < 256; i++) {
        const packed: number = Number.parseInt(entry.rgba8[i], 16) >>> 0;
        assert.equal(a[i * 4 + 0], packed & 0xff, `${entry.name}[${i}].r`);
        assert.equal(a[i * 4 + 1], (packed >>> 8) & 0xff, `${entry.name}[${i}].g`);
        assert.equal(a[i * 4 + 2], (packed >>> 16) & 0xff, `${entry.name}[${i}].b`);
        assert.equal(a[i * 4 + 3], 255, `${entry.name}[${i}].a`);
      }
    }
  }
});

test('preparePanel preserves and maps all 16 blueprint colormaps on heatmaps', () => {
  for (const name of BLUEPRINT_COLORMAP_NAMES) {
    const panel: BlueprintPanel = {
      id: 'h',
      primitive: 'heatmap',
      bind: { values: 't' },
      options: { colormap: name, range: [0, 1] },
    };
    const blueprint: Blueprint = {
      caliper_blueprint: 4,
      source: [{ id: 't', catalog: 'tensor:t' }],
      panel: [panel],
    };
    const result: PanelDataResult = {
      panel: 'h',
      primitive: 'heatmap',
      version: 'v1',
      unchanged: false,
      error: null,
      state: null,
      bounds: [],
      data: {
        source_rows: 1,
        source_cols: 2,
        stride_rows: 1,
        stride_cols: 1,
        values: { dtype: 'f32', shape: [1, 2], base64: encodeF32([0, 1]) },
      },
    };
    const prepared = preparePanel(blueprint, panel, result);
    assert.ok(prepared.grid);
    assert.equal(prepared.grid.colormap, name);
    const table = lut(name);
    assert.deepEqual([...prepared.grid.rgba.slice(0, 4)], [...table.slice(0, 4)], `${name} low`);
    assert.deepEqual([...prepared.grid.rgba.slice(4, 8)], [...table.slice(255 * 4, 256 * 4)], `${name} high`);
  }
});

test('palette.gen.ts, FLAT_POINT, and views/theme.ts match shared_colors.json', () => {
  for (const t of shared.theme.tokens) {
    assert.deepEqual([...TOKENS[t.name]], t.rgb, t.name);
  }
  assert.deepEqual(
    HOUSE_PIGMENTS.map((c) => [...c]),
    shared.theme.house_pigments.map((n) => [...TOKENS[n]]),
  );
  const flat = shared.theme.untokenized.find((u) => u.name === 'flat_point')!;
  assert.deepEqual([...FLAT_POINT], flat.rgba.slice(0, 3));
  assert.deepEqual(CATEGORICAL.map((c) => [...c]), shared.categorical_palette);
  const hex = (rgb: readonly [number, number, number]) =>
    `#${rgb.map((v) => v.toString(16).padStart(2, '0')).join('')}`;
  const tokByName = Object.fromEntries(shared.theme.tokens.map((t) => [t.name, t.rgb]));
  assert.deepEqual({ ...C }, {
    deep: hex(tokByName.deep),
    ground: hex(tokByName.ground),
    plate: hex(tokByName.plate),
    ruleFaint: hex(tokByName.rule_faint),
    rule: hex(tokByName.rule),
    parchment: hex(tokByName.parchment),
    secondary: hex(tokByName.secondary),
    faint: hex(tokByName.faint),
    bronze: hex(tokByName.bronze),
  });
});

test('parseBoundText and formatBoundText match bound_text.cpp formats, escapes, limits, and refusals', () => {
  const one = (format: string, value: unknown): string => {
    const parsed = parseBoundText(format, ['v']);
    assert.ok(parsed, `expected valid format: ${format}`);
    return formatBoundText(parsed, { v: value });
  };

  // Exact signal_gain_explorer fixture format string
  const demo = parseBoundText('Latest {value:.3f}  |  Gain {gain:.2f}  |  Boosts {boosts:d}', ['value', 'gain', 'boosts']);
  assert.ok(demo);
  assert.equal(
    formatBoundText(demo, { value: 0.7452, gain: 1.5, boosts: 0 }),
    'Latest 0.745  |  Gain 1.50  |  Boosts 0',
  );

  // Number formats
  const x = 12345.678;
  assert.equal(one('{v:d}', x), '12346');
  assert.equal(one('{v:,d}', x), '12,346');
  assert.equal(one('{v:.2f}', x), '12345.68');
  assert.equal(one('{v:,.2f}', 1234567.891), '1,234,567.89');
  assert.equal(one('{v:,d}', -1234567), '-1,234,567');
  assert.equal(one('{v:d}', -0.4), '0');
  assert.equal(one('{v:.2e}', x), '1.23e+04');
  assert.equal(one('{v:.3g}', x), '1.23e+04');
  assert.equal(one('{v:.1%}', x), '1234567.8%');
  assert.equal(one('{v:,.1%}', x), '1,234,567.8%');
  assert.equal(one('{v:.0%}', 0.25), '25%');
  assert.equal(one('{v:f}', 1.5), '1.500000');
  assert.equal(one('{v:si.3}', x), '12.3k');
  assert.equal(one('{v:si}', 999950.0), '1.00M');
  assert.equal(one('{v:si.2}', 0.00123), '1.2m');
  assert.equal(one('{v:si}', -4.2e-6), '-4.20\u00b5');
  assert.equal(one('{v:si}', 0), '0');
  assert.equal(one('{v:si.1}', 5.0), '5');
  assert.equal(one('{v:s}', 'abc'), 'abc');
  assert.equal(one('{v:s}', 3), '3');
  assert.equal(one('{v:s}', 0.125), '0.125');
  assert.equal(one('{v}', x), '12345.7');
  assert.equal(one('{v}', true), 'true');

  // Non-finite numbers and panel_data string encodings
  assert.equal(one('{v:.3f}', Number.NaN), 'nan');
  assert.equal(one('{v:d}', -Infinity), '-inf');
  assert.equal(one('{v:.3f}', 'NaN'), 'nan');
  assert.equal(one('{v:.2f}', 'inf'), 'inf');
  assert.equal(one('{v:d}', '-inf'), '-inf');

  // Null, missing, arrays, shapes, mismatched types, and escaped braces
  assert.equal(one('Loss {v:.3f}', null), 'Loss \u2013');
  assert.equal(one('Loss {v:.3f}', undefined), 'Loss \u2013');
  assert.equal(one('{v:.3f}', 'text'), '?');
  assert.equal(one('{v:d}', true), '?');
  assert.equal(one('{v:d}', {}), '?');
  assert.equal(one('{v:.2f}', [0.5]), '0.50');
  assert.equal(one('{v:.2f}', [1, 2, 3]), '[3]');
  assert.equal(one('{v}', [[1, 2], [3, 4]]), '[2, 2]');
  assert.equal(one('{v:.2f}', { shape: [8, 64] }), '[8, 64]');
  assert.equal(one('{{v}} = {v} }}', 2), '{v} = 2 }');

  // Invalid syntax and grammar limits
  for (const bad of [
    '{w}', '{}', '{v', '{v {v}}', 'a } b', '{v:}', '{v:x}', '{v:.2d}', '{v:,s}',
    '{v:.3s}', '{v:,si}', '{v:si.0}', '{v:.21f}', '{v:.f}', '{v:10.2f}', '{v:>8}',
    '{v.real}', '{v[0]}', '{v!r}', '{v:.2f:.2f}', 'a'.repeat(1025), '{v}'.repeat(17),
  ]) {
    assert.equal(parseBoundText(bad, ['v']), null, `expected refusal for ${bad}`);
  }
  assert.ok(parseBoundText('{v:.20f}', ['v']));
  assert.ok(parseBoundText('\u00e9'.repeat(1024), []));
  assert.ok(parseBoundText('{v}'.repeat(16), ['v']));

  // Output capped at 1,024 code points with trailing ellipsis
  const longFmt = parseBoundText('x'.repeat(1000) + '{v}', ['v']);
  assert.ok(longFmt);
  const capped = formatBoundText(longFmt, { v: 'y'.repeat(100) });
  assert.equal(Array.from(capped).length, 1024);
  assert.equal(capped.endsWith('\u2026'), true);
  assert.equal(formatBoundText(longFmt, { v: 'ok' }).length, 1002);
});

test('preparePanel and resolveBoundText merge state defaults, server fields, localState, and picks', () => {
  const panel: BlueprintPanel = {
    id: 'summary',
    primitive: 'text',
    title: 'Shared State',
    bind: { value: 'signal.raw' },
    options: {
      format: 'Latest {value:.3f}  |  Gain {gain:.2f}  |  Boosts {boosts:d}  |  Pick {picked:d}',
      fields: {
        gain: { state: 'gain' },
        boosts: { state: 'boost_clicks' },
        picked: { selection: 'explorer', field: 'row', default: -1 },
      },
    },
  };
  const blueprint: Blueprint = {
    caliper_blueprint: 4,
    source: [{ id: 'signal', catalog: 'table:signal' }],
    state: [
      { id: 'gain', type: 'number', default: 1.5 },
      { id: 'boost_clicks', type: 'integer', default: 0 },
    ],
    panel: [panel],
  };

  // Falls back to blueprint state defaults and ref.default when server fields are absent
  const withoutServerFields: PanelDataResult = {
    panel: 'summary',
    primitive: 'text',
    version: 'v1',
    unchanged: false,
    error: null,
    state: null,
    bounds: [],
    data: { value: 0.7452 },
  };
  const prepDefault = preparePanel(blueprint, panel, withoutServerFields);
  assert.ok(prepDefault.text);
  assert.equal(prepDefault.text.bound, true);
  assert.equal(resolveBoundText(prepDefault.text), 'Latest 0.745  |  Gain 1.50  |  Boosts 0  |  Pick -1');

  // Server fields override blueprint defaults; live localState and localPicks override server fields immediately
  const withServerFields: PanelDataResult = {
    ...withoutServerFields,
    data: { value: 0.7452, fields: { gain: 2.0, boosts: 1, picked: 4 } },
  };
  const prepServer = preparePanel(blueprint, panel, withServerFields);
  assert.ok(prepServer.text);
  assert.equal(resolveBoundText(prepServer.text), 'Latest 0.745  |  Gain 2.00  |  Boosts 1  |  Pick 4');
  assert.equal(
    resolveBoundText(prepServer.text, {
      localState: { gain: 3.25, boost_clicks: 7 },
      localPicks: { explorer: { row: 12 } },
    }),
    'Latest 0.745  |  Gain 3.25  |  Boosts 7  |  Pick 12',
  );
  // Cleared local pick (null) falls back to ref.default rather than stale server field
  assert.equal(
    resolveBoundText(prepServer.text, {
      localPicks: { explorer: null },
    }),
    'Latest 0.745  |  Gain 2.00  |  Boosts 1  |  Pick -1',
  );
});

test('ordinary panels retain complete data until all source steps agree', () => {
  const panel: BlueprintPanel = { id: 'value', primitive: 'text', bind: { value: 'left' } };
  const blueprint: Blueprint = { caliper_blueprint: 4, panel: [panel] };
  const result: PanelDataResult = {
    panel: 'value', primitive: 'text', version: '1', unchanged: false,
    error: null, state: null, bounds: [], data: { value: 10 },
    source_gate: { ready: 1, total: 2, complete: false, unavailable: false, step: 1,
      title: 'View Loading', detail: '1 of 2 sources are ready.' },
  };
  const first = preparePanel(blueprint, panel, result);
  assert.equal(first.text, undefined);
  result.source_gate = { ...result.source_gate!, ready: 2, complete: true };
  const complete = preparePanel(blueprint, panel, result, first);
  assert.equal(complete.text?.value, '10');
  result.source_gate = { ...result.source_gate, ready: 1, complete: false, step: 2 };
  result.data = { value: 20 };
  const held = preparePanel(blueprint, panel, result, complete);
  assert.equal(held.text?.value, '10');
  result.source_gate = { ...result.source_gate, ready: 2, complete: true };
  const next = preparePanel(blueprint, panel, result, held);
  assert.equal(next.text?.value, '20');
  result.source_gate = { ...result.source_gate, ready: 1, complete: false, unavailable: true,
    title: 'Source Unavailable', detail: 'No data for the source right.\nStart the run, or publish this source.' };
  const empty = preparePanel(blueprint, panel, result, next);
  assert.equal(empty.text, undefined);
  assert.equal(empty.hasCompleteFrame, undefined);
});
