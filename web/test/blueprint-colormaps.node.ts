import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

import { COLORMAPS } from '../src/protocol/messages.js';
import { colormapLut } from '../src/render/colormap.js';
import { FLAT_POINT, BLUEPRINT_COLORMAP_NAMES, isBlueprintColormapName, blueprintColormapLut } from '../src/render/colormaps.gen.js';
import { CATEGORICAL, HOUSE_PIGMENTS, TOKENS } from '../src/render/palette.gen.js';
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

test('live wire COLORMAPS, colormapLut, and blueprintColormapLut expose all 16 colormaps matching shared_colors.json', () => {
  const wantNames = shared.colormaps.entries.map((e) => e.name);
  assert.deepEqual([...BLUEPRINT_COLORMAP_NAMES], wantNames);
  assert.deepEqual([...COLORMAPS], wantNames);
  assert.equal(isBlueprintColormapName('cividis'), true);
  assert.equal(isBlueprintColormapName('berlin'), true);
  assert.equal(isBlueprintColormapName('jet'), false);

  for (const entry of shared.colormaps.entries) {
    const name = entry.name as (typeof BLUEPRINT_COLORMAP_NAMES)[number];
    const a = blueprintColormapLut(name);
    const c = colormapLut(name);
    assert.equal(a.length, 1024, entry.name);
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
