// Accurate Agent Log data and renderer for the Word Attribution section (#attribution).
// Every command name, argument key, and return field matches origin/main:src/builder/commands/command_table.json.
// Every tensor shape, stat, layer count, line count, and piece hash comes from real recorded data and piece_ref/.

import { snapOffset } from './line-snap.js?v=202611302030';

export const QUESTION = 'Where does each word of the prompt land in the image?';

// Normalized logProgress thresholds in [0, 1]:
// 0.00      : user prompt sent into transcript
// 0.015..0.860 : workspace inspection, generate.py hook permission, attention stats, DAAM plan,
//                piece.check, piece.update (4 files), preview.begin..preview.diff (6 staged edits)
// 0.862..0.920 : user clicks Accept on preview card -> preview.commit (ui origin) completes at 0.92
// 0.924..0.956 : program.status confirms 51 evaluations running on script + viewer draw half
// 0.958..1.000 : Final Summary + Sternbild DONE divider rule
export const COMMIT_AT = 0.92;

const PIECE_HASH_FULL = 'sha256:4853c3fdc3c2d4c6f49ee055198e32d1cb48f7026d62e9a4b736b09124039fac';
const PIECE_HASH_SHORT = 'sha256:4853c3fdc3c2';

// Verified log entries grounded in origin/main, caliper-diffusion/attribution/{run.json,raw.npz}, and piece_ref/.
const LOG_ENTRIES = [
  {
    id: 'app-info',
    kind: 'tool',
    cmd: 'app.info',
    argsInline: '',
    resultLine: 'abi_epoch: 4 \u00b7 sdk: "0.3.0" \u00b7 libtorch: "2.5.1"',
    detail: {
      args: {},
      result: {
        abi_epoch: 4,
        sdk: '0.3.0',
        libtorch: '2.5.1',
      },
    },
    tStart: 0.015,
    tDone: 0.050,
  },
  {
    id: 'blueprint-get',
    kind: 'tool',
    cmd: 'blueprint.get',
    argsInline: '',
    resultLine: 'open: true \u00b7 dirty: false \u00b7 id: null \u00b7 panels: [image (primitive: "image")]',
    detail: {
      args: {},
      result: {
        open: true,
        id: null,
        dirty: false,
        open_in_app: true,
        panels: [{ id: 'image', primitive: 'image', title: 'Image' }],
      },
    },
    tStart: 0.055,
    tDone: 0.095,
  },
  {
    id: 'catalog-list',
    kind: 'tool',
    cmd: 'catalog.list',
    argsInline: 'kind="live"',
    resultLine: 'entries: live:x0, live:activations, live:weights, *.act \u00b7 truncated: false (no attn2 softmax)',
    detail: {
      args: { kind: 'live' },
      result: {
        entries: ['live:x0', 'live:activations', 'live:weights', 'live:*.act'],
        truncated: false,
        warnings: [],
        note: 'Diffusers AttnProcessor2_0 fuses SDPA, so post-softmax attn2 weights are absent from catalog.list.',
      },
    },
    tStart: 0.100,
    tDone: 0.145,
  },
  {
    id: 'intervene-points',
    kind: 'tool',
    cmd: 'intervene.points',
    argsInline: 'match="*attn2"',
    resultLine: '16 Attention modules (down_blocks.{0,1,2}, mid_block, up_blocks.{1,2,3}) \u00b7 sides 64\u00d75, 32\u00d75, 16\u00d75, 8\u00d71',
    detail: {
      args: { match: '*attn2' },
      result: {
        count: 16,
        type: 'Attention',
        kind: 'module',
        spatial_sides: {
          64: 5,
          32: 5,
          16: 5,
          8: 1,
        },
        blocks: [
          'down_blocks.0.attentions.{0,1} (64)',
          'down_blocks.1.attentions.{0,1} (32)',
          'down_blocks.2.attentions.{0,1} (16)',
          'mid_block.attentions.0 (8)',
          'up_blocks.1.attentions.{0,1,2} (16)',
          'up_blocks.2.attentions.{0,1,2} (32)',
          'up_blocks.3.attentions.{0,1,2} (64)',
        ],
      },
    },
    tStart: 0.150,
    tDone: 0.195,
  },
  {
    id: 'edit-generate',
    kind: 'permission',
    tag: 'PERMISSION',
    cmd: 'edit generate.py',
    argsInline: '+54 lines \u00b7 AttnProcessor + publish(attn2.s{64,32,16,8}, x0)',
    runningStat: 'waiting',
    doneStat: 'approved',
    resultLine: 'approved \u00b7 hooks 16 *.attn2 with AttnProcessor(), publishes s64/s32/s16/s8 (f32) & x0 (u8) via caliper.show + caliper.interp.publish',
    detail: {
      tool: 'file.edit',
      file: 'generate.py',
      added_lines: 54,
      decision: 'Allow once',
      publishes: [
        'attn2.s64 [40, 11, 64, 64] f32',
        'attn2.s32 [40, 11, 32, 32] f32',
        'attn2.s16 [40, 11, 16, 16] f32',
        'attn2.s8  [8, 11, 8, 8] f32',
        'x0        [512, 512, 4] u8',
      ],
      api: ['AttnProcessor()', 'caliper.interp.publish', 'caliper.show', 'caliper.step'],
    },
    tStart: 0.200,
    tDone: 0.265,
  },
  {
    id: 'catalog-describe',
    kind: 'tool',
    cmd: 'catalog.describe',
    argsInline: 'id="live:attn2.s64"',
    resultLine: 'kind: "live" \u00b7 dtype: "f32" \u00b7 shape: [40, 11, 64, 64] \u00b7 bytes: 7208960 \u00b7 wire: true',
    detail: {
      args: { id: 'live:attn2.s64' },
      result: {
        entry: {
          id: 'live:attn2.s64',
          kind: 'live',
          name: 'attn2.s64',
          dtype: 'f32',
          shape: [40, 11, 64, 64],
          bytes: 7208960,
          wire: true,
        },
        sibling_views: {
          'live:attn2.s32': { dtype: 'f32', shape: [40, 11, 32, 32], bytes: 1802240 },
          'live:attn2.s16': { dtype: 'f32', shape: [40, 11, 16, 16], bytes: 450560 },
          'live:attn2.s8': { dtype: 'f32', shape: [8, 11, 8, 8], bytes: 22528 },
          'live:x0': { dtype: 'u8', shape: [512, 512, 4], bytes: 1048576 },
        },
      },
    },
    tStart: 0.270,
    tDone: 0.315,
  },
  {
    id: 'catalog-sample',
    kind: 'tool',
    cmd: 'catalog.sample',
    argsInline: 'id="live:attn2.s64" start=[0,0,0,0] count=[1,11,8,8]',
    resultLine: 'count: 1802240 \u00b7 min: 0 \u00b7 max: 1 \u00b7 mean: 0.086 \u00b7 std: 0.2621 \u00b7 nonfinite: 0 \u00b7 11 tokens \u00b7 7 words \u00b7 51 evals',
    detail: {
      args: { id: 'live:attn2.s64', start: [0, 0, 0, 0], count: [1, 11, 8, 8] },
      result: {
        id: 'live:attn2.s64',
        kind: 'live',
        dtype: 'f32',
        shape: [40, 11, 64, 64],
        stats: {
          count: 1802240,
          min: 0,
          max: 1,
          mean: 0.086,
          std: 0.2621,
          nonfinite: 0,
        },
        tokens: ['<|startoftext|>', 'a', 'coral', 'reef', ',', 'underwater', 'photograph', ',', 'soft', 'light', '<|endoftext|>'],
        words: ['a', 'coral', 'reef', 'underwater', 'photograph', 'soft', 'light'],
        evaluations: 51,
      },
    },
    tStart: 0.320,
    tDone: 0.375,
  },
  {
    id: 'daam-plan',
    kind: 'plan',
    tag: 'PLAN',
    lines: [
      'Use DAAM (ACL 2023): sum conditional attn2 maps over 51 evaluations, skip the 8\u00d78 mid-block, and bicubic-upsample sides 64, 32, and 16.',
      'Clamp at zero, average 15 layers \u00d7 8 heads (120 maps) per word, and stack all 7 jet layers over the 512\u00d7512 x0 plinth.',
    ],
    tStart: 0.380,
    tDone: 0.430,
  },
  {
    id: 'piece-check',
    kind: 'tool',
    cmd: 'piece.check',
    argsInline: 'piece.name="word_attribution" version=1',
    resultLine: `ok: true \u00b7 passes: derive[0..2] ok, draw[0..1] ok \u00b7 messages: [] \u00b7 hash: "${PIECE_HASH_SHORT}"`,
    detail: {
      args: {
        piece: {
          name: 'word_attribution',
          version: 1,
          imports: ['colormap@1', 'pick@1', 'camera@1'],
          inputs: ['attn_64 (f32, 4D)', 'attn_32 (f32, 4D)', 'attn_16 (f32, 4D)', 'x0 (u8, 3D)'],
          params: ['selected (i32, -1..6)'],
          resources: ['accum', 'maps', 'frame', 'words_meta', 'labels'],
        },
      },
      result: {
        ok: true,
        hash: PIECE_HASH_FULL,
        passes: [
          { half: 'derive', index: 0, ok: true },
          { half: 'derive', index: 1, ok: true },
          { half: 'derive', index: 2, ok: true },
          { half: 'draw', index: 0, ok: true },
          { half: 'draw', index: 1, ok: true },
        ],
        messages: [],
      },
    },
    tStart: 0.435,
    tDone: 0.490,
  },
  {
    id: 'piece-update',
    kind: 'tool',
    cmd: 'piece.update',
    argsInline: 'piece.name="word_attribution" version=1',
    resultLine: `version: 1 \u00b7 path: "pieces/word_attribution/1/" \u00b7 hash: "${PIECE_HASH_SHORT}"`,
    files: [
      {
        name: 'piece.toml',
        lines: 132,
        desc: 'Manifest: 4 tensor inputs, selected param, 5 resources, 3 derive + 2 draw passes, pick & labels',
      },
      {
        name: 'common.wgsl',
        lines: 39,
        desc: '64\u00d764 constants, 7 token indices [1,2,3,5,6,8,9], bicubic (a=-0.75), jet ramp',
      },
      {
        name: 'derive.wgsl',
        lines: 133,
        desc: 'accumulate_daam (120 heads, bicubic 64\u00d764, min-max), write_frame (x0), place_labels (7)',
      },
      {
        name: 'draw.wgsl',
        lines: 78,
        desc: 'plinth_vs/fs (512\u00d7512 x0 + 50% jet blend) and layer_vs/fs (7 pickable word planes, bronze lift)',
      },
    ],
    detail: {
      args: { piece: { name: 'word_attribution', version: 1 } },
      result: {
        name: 'word_attribution',
        version: 1,
        path: 'pieces/word_attribution/1/',
        hash: PIECE_HASH_FULL,
        messages: [],
      },
    },
    tStart: 0.495,
    tDone: 0.560,
  },
  {
    id: 'preview-begin',
    kind: 'tool',
    cmd: 'preview.begin',
    argsInline: 'id="word-attr"',
    resultLine: 'id: "word-attr" \u00b7 panel: null \u00b7 source: null',
    detail: {
      args: { id: 'word-attr' },
      result: { id: 'word-attr', panel: null, source: null },
    },
    tStart: 0.565,
    tDone: 0.600,
  },
  {
    id: 'state-create',
    kind: 'tool',
    cmd: 'state.create',
    argsInline: 'id="selected_word" type="integer" default=-1 min=-1 max=6',
    resultLine: 'id: "selected_word" \u00b7 applied: true (preview word-attr)',
    detail: {
      header: 'X-Caliper-Preview: word-attr',
      args: { id: 'selected_word', type: 'integer', default: -1, min: -1, max: 6 },
      result: { id: 'selected_word', applied: true, warnings: [] },
    },
    tStart: 0.605,
    tDone: 0.640,
  },
  {
    id: 'panel-create',
    kind: 'tool',
    cmd: 'panel.create',
    argsInline: 'id="word_attribution" primitive="scene" title="Word Attribution"',
    resultLine: 'id: "word_attribution" \u00b7 applied: true (preview word-attr)',
    detail: {
      header: 'X-Caliper-Preview: word-attr',
      args: {
        id: 'word_attribution',
        primitive: 'scene',
        title: 'Word Attribution',
        bind: { scene: 'live:model' },
        options: { exclude: ['**'], axes: false, up: '+y' },
      },
      result: { id: 'word_attribution', applied: true, warnings: [] },
    },
    tStart: 0.645,
    tDone: 0.680,
  },
  {
    id: 'program-create',
    kind: 'tool',
    cmd: 'program.create',
    argsInline: 'id="word_attr" piece="word_attribution@1" panel="word_attribution"',
    resultLine: 'id: "word_attr" \u00b7 applied: true (preview word-attr) \u00b7 messages: []',
    detail: {
      header: 'X-Caliper-Preview: word-attr',
      args: {
        id: 'word_attr',
        piece: { name: 'word_attribution', version: 1, from: 'workspace' },
        panel: 'word_attribution',
        bind: {
          attn_64: 'live:attn2.s64',
          attn_32: 'live:attn2.s32',
          attn_16: 'live:attn2.s16',
          x0: 'live:x0',
        },
        params: { selected: { state: 'selected_word' } },
      },
      result: { id: 'word_attr', applied: true, messages: [], warnings: [] },
    },
    tStart: 0.685,
    tDone: 0.725,
  },
  {
    id: 'panel-patch',
    kind: 'tool',
    cmd: 'panel.patch',
    argsInline: 'id="word_attribution" patch={bind.scene:null, options.exclude:null}',
    resultLine: 'applied: true (preview word-attr)',
    detail: {
      header: 'X-Caliper-Preview: word-attr',
      args: {
        id: 'word_attribution',
        patch: { bind: { scene: null }, options: { exclude: null } },
      },
      result: { applied: true, warnings: [] },
    },
    tStart: 0.730,
    tDone: 0.760,
  },
  {
    id: 'layout-place',
    kind: 'tool',
    cmd: 'layout.place',
    argsInline: 'panel="word_attribution" target="image" where="beside" ratio=0.5',
    resultLine: 'applied: true (preview word-attr)',
    detail: {
      header: 'X-Caliper-Preview: word-attr',
      args: { panel: 'word_attribution', target: 'image', where: 'beside', ratio: 0.5 },
      result: { applied: true, warnings: [] },
    },
    tStart: 0.765,
    tDone: 0.795,
  },
  {
    id: 'panel-remove',
    kind: 'tool',
    cmd: 'panel.remove',
    argsInline: 'id="image"',
    resultLine: 'id: "image" \u00b7 applied: true (preview word-attr)',
    detail: {
      header: 'X-Caliper-Preview: word-attr',
      args: { id: 'image' },
      result: { id: 'image', applied: true, warnings: [] },
    },
    tStart: 0.800,
    tDone: 0.828,
  },
  {
    id: 'preview-diff',
    kind: 'tool',
    cmd: 'preview.diff',
    argsInline: 'id="word-attr"',
    resultLine: 'id: "word-attr" \u00b7 edits: 6 \u00b7 warnings: []',
    detail: {
      args: { id: 'word-attr' },
      result: { id: 'word-attr', edits: 6, warnings: [], panel: null, source: null },
    },
    tStart: 0.832,
    tDone: 0.860,
  },
  {
    id: 'preview-approval',
    kind: 'preview',
    previewId: 'word-attr',
    edits: 6,
    summary: 'state selected_word \u00b7 panel word_attribution \u00b7 program word_attr \u00b7 remove image',
    tStart: 0.862,
    tPress: 0.886,
    tDone: 0.896,
  },
  {
    id: 'preview-commit',
    kind: 'tool',
    cmd: 'preview.commit',
    originBadge: 'ui',
    argsInline: 'id="word-attr"',
    resultLine: 'id: "word-attr" \u00b7 edits: 6 \u00b7 warnings: []',
    detail: {
      origin: 'ui (invoked by user Accept in Caliper)',
      args: { id: 'word-attr' },
      result: { id: 'word-attr', edits: 6, warnings: [] },
    },
    tStart: 0.896,
    tDone: COMMIT_AT,
  },
  {
    id: 'program-status',
    kind: 'tool',
    cmd: 'program.status',
    argsInline: 'id="word_attr"',
    resultLine: 'kind: "piece" \u00b7 host: "script" \u00b7 state: "running" \u00b7 runs: 51 \u00b7 last_step: 51 \u00b7 draw: {state: "running", resource_step: 51}',
    detail: {
      args: { id: 'word_attr' },
      result: {
        programs: [
          {
            id: 'word_attr',
            kind: 'piece',
            host: 'script',
            state: 'running',
            runs: 51,
            last_step: 51,
            piece: {
              name: 'word_attribution',
              version: 1,
              from: 'workspace',
              hash: PIECE_HASH_FULL,
            },
            draw: {
              state: 'running',
              resource_step: 51,
              draws: 2,
              instances: 8,
              error: null,
              warning: null,
            },
          },
        ],
      },
    },
    tStart: 0.924,
    tDone: 0.956,
  },
  {
    id: 'final-summary',
    kind: 'summary',
    body: 'Built the Word Attribution instrument from workspace piece word_attribution@1, bound to the 15 active cross-attention layers and x0.',
    meta: '7 words \u00b7 15 layers \u00d7 8 heads \u00b7 51 evals \u00b7 click a layer to focus, drag to orbit',
    tStart: 0.958,
    tDone: 0.986,
  },
  {
    id: 'turn-done',
    kind: 'done',
    tStart: 0.986,
    tDone: 1.000,
  },
];

// Zero-specificity (:where) Sternbild fallback styles so landing.css always wins if it defines a rule,
// while every inner sub-element renders cleanly with square plates and Sternbild tokens out of the box.
const DEFAULT_STYLES = `
:where(.at-chat) { position: relative; flex: 1; min-height: 0; overflow: hidden; padding: 0; font: 12px/1.4 var(--text, "Plex Condensed", sans-serif); }
:where(.at-log-track) { display: flex; flex-direction: column; gap: 6px; padding: 10px 14px 12px 12px; will-change: transform; }
:where(.at-scrollbar) { position: absolute; top: 4px; right: 3px; bottom: 4px; width: 4px; pointer-events: none; }
:where(.at-sthumb) { width: 100%; background: #3a3833; border-radius: 0; will-change: transform; }
:where(.at-agstate) { margin-left: auto; display: inline-flex; align-items: center; gap: 6px; font: 10.5px/1 "Plex Mono", ui-monospace, Menlo, monospace; color: #8f897c; letter-spacing: .04em; text-transform: lowercase; }
:where(.at-agstate.is-running) { color: #c1baaa; }
:where(.at-agdia) { display: inline-block; width: 6px; height: 6px; background: #b38b59; transform: rotate(45deg); flex: none; }
:where(.at-user) { align-self: stretch; max-width: 100%; padding: 7px 10px; background: #201f1c; border: 1px solid #2c2b28; border-radius: 0; color: #e8e0d0; font: 12.5px/1.38 var(--text, "Plex Condensed", sans-serif); }
:where(.at-log-tool) { display: flex; flex-direction: column; gap: 3px; min-width: 0; }
:where(.at-t-head) { display: flex; align-items: center; gap: 6px; height: 20px; min-width: 0; padding: 0 2px; white-space: nowrap; cursor: pointer; user-select: none; border-radius: 0; }
:where(.at-t-head:hover) { background: #201f1c; }
:where(.at-t-head:focus-visible) { outline: 1px solid #b38b59; outline-offset: -1px; }
:where(.at-t-dia) { flex: none; width: 6px; height: 6px; transform: rotate(45deg); box-sizing: border-box; background: transparent; border: 1px solid #8f897c; }
:where(.at-log-tool[data-state="running"] .at-t-dia) { background: #b38b59; border-color: #b38b59; }
:where(.at-log-tool[data-state="done"] .at-t-dia) { background: #c1baaa; border-color: #c1baaa; }
:where(.at-t-caret) { flex: none; width: 9px; text-align: center; font: 9px/1 var(--text, "Plex Condensed", sans-serif); color: #8f897c; }
:where(.at-t-tag) { flex: none; font: 400 10.5px/1 var(--text, "Plex Condensed", sans-serif); letter-spacing: .12em; text-transform: uppercase; color: #b38b59; }
:where(.at-log-tool[data-state="done"] .at-t-tag) { color: #8f897c; }
:where(.at-t-cmd) { flex: none; font: 11.5px/1 "Plex Mono", ui-monospace, Menlo, monospace; color: #e8e0d0; }
:where(.at-t-origin) { flex: none; padding: 1px 4px; border: 1px solid #393836; font: 9.5px/1.1 "Plex Mono", ui-monospace, Menlo, monospace; color: #8f897c; text-transform: lowercase; }
:where(.at-t-args) { min-width: 0; overflow-wrap: anywhere; font: 11px/1.2 "Plex Mono", ui-monospace, Menlo, monospace; color: #8f897c; }
:where(.at-t-stat) { margin-left: auto; flex: none; padding-left: 6px; font: 10.5px/1 "Plex Mono", ui-monospace, Menlo, monospace; color: #8f897c; }
:where(.at-log-tool[data-state="running"] .at-t-stat) { color: #b38b59; }
:where(.at-t-res) { margin-left: 14px; padding: 2px 8px; border-left: 1px solid #2c2b28; background: #141311; font: 11px/1.4 "Plex Mono", ui-monospace, Menlo, monospace; color: #c1baaa; min-width: 0; overflow-wrap: anywhere; }
:where(.at-log-tool.is-user-open .at-t-res) { white-space: pre-wrap; overflow: visible; text-overflow: clip; }
:where(.at-t-detail) { display: none; margin: 5px 0 2px; padding-top: 5px; border-top: 1px solid #2c2b28; color: #8f897c; font: 10.5px/1.42 "Plex Mono", ui-monospace, Menlo, monospace; white-space: pre-wrap; word-break: break-word; }
:where(.at-log-tool.is-user-open .at-t-detail) { display: block; }
:where(.at-t-files) { display: flex; flex-direction: column; gap: 2px; margin-left: 14px; padding: 4px 8px; border-left: 1px solid #2c2b28; background: #141311; min-width: 0; }
:where(.at-t-file) { display: flex; flex-wrap: wrap; align-items: baseline; gap: 0 8px; min-width: 0; font: 11px/1.4 "Plex Mono", ui-monospace, Menlo, monospace; color: #c1baaa; }
:where(.at-t-fname) { flex: none; color: #e8e0d0; }
:where(.at-t-flines) { flex: none; color: #8f897c; font-size: 10.5px; }
:where(.at-t-fdesc) { min-width: 0; flex: 1 1 14em; overflow-wrap: anywhere; color: #c1baaa; font-family: var(--text, "Plex Condensed", sans-serif); font-size: 11.5px; }
:where(.at-log-tag) { flex: none; font: 10.5px/1 var(--text, "Plex Condensed", sans-serif); letter-spacing: .12em; text-transform: uppercase; color: #8f897c; }
:where(.at-log-plan) { display: flex; flex-direction: column; gap: 3px; padding: 6px 9px; background: #141311; border: 1px solid #2c2b28; border-left: 2px solid #8f8672; color: #c1baaa; font: 12px/1.42 var(--text, "Plex Condensed", sans-serif); }
:where(.at-log-plan p) { margin: 0; }
:where(.at-log-preview) { display: flex; flex-direction: column; gap: 5px; padding: 7px 9px; background: #12110f; border: 1px solid #b38b59; border-radius: 0; }
:where(.at-log-preview[data-state="accepted"]) { background: #141311; border-color: #2c2b28; gap: 2px; padding: 5px 9px; }
:where(.at-pv-head) { display: flex; align-items: center; gap: 7px; white-space: nowrap; min-width: 0; }
:where(.at-pv-tag) { flex: none; font: 400 10.5px/1 var(--text, "Plex Condensed", sans-serif); letter-spacing: .12em; text-transform: uppercase; color: #b38b59; }
:where(.at-log-preview[data-state="accepted"] .at-pv-tag) { color: #8f897c; }
:where(.at-pv-id) { flex: none; font: 11.5px/1 "Plex Mono", ui-monospace, Menlo, monospace; color: #e8e0d0; }
:where(.at-pv-meta) { min-width: 0; overflow-wrap: anywhere; font: 11px/1 "Plex Mono", ui-monospace, Menlo, monospace; color: #8f897c; }
:where(.at-pv-stat) { margin-left: auto; flex: none; font: 10.5px/1 "Plex Mono", ui-monospace, Menlo, monospace; color: #b38b59; }
:where(.at-log-preview[data-state="accepted"] .at-pv-stat) { color: #8f897c; }
:where(.at-pv-foot) { display: flex; align-items: center; gap: 8px; min-width: 0; }
:where(.at-pv-desc) { min-width: 0; overflow-wrap: anywhere; flex: 1; font: 11px/1.3 "Plex Mono", ui-monospace, Menlo, monospace; color: #c1baaa; }
:where(.at-pv-btn) { flex: none; height: 22px; padding: 0 10px; background: transparent; border: 1px solid #b38b59; border-radius: 0; color: #e8e0d0; font: 11px/1 var(--text, "Plex Condensed", sans-serif); letter-spacing: .08em; text-transform: uppercase; cursor: pointer; }
:where(.at-pv-btn:hover) { background: #2a2925; }
:where(.at-pv-btn.is-pressing) { background: #b38b59; color: #12110f; }
:where(.at-log-preview[data-state="accepted"] .at-pv-foot) { display: none; }
:where(.at-log-summary) { display: flex; flex-direction: column; gap: 4px; padding: 6px 9px; background: #201f1c; border-left: 2px solid #b38b59; color: #e8e0d0; font: 12px/1.4 var(--text, "Plex Condensed", sans-serif); }
:where(.at-log-summary p) { margin: 0; }
:where(.at-sum-meta) { font: 10.5px/1.35 "Plex Mono", ui-monospace, Menlo, monospace; color: #8f897c; }
:where(.at-log-done) { display: flex; align-items: center; gap: 8px; padding-top: 2px; }
:where(.at-done-tag) { flex: none; font: 10px/1 var(--text, "Plex Condensed", sans-serif); letter-spacing: .1em; text-transform: uppercase; color: #8f897c; }
:where(.at-done-rule) { flex: 1; height: 1px; background: #2c2b28; }
`;

const clamp01 = (v) => Math.min(1, Math.max(0, v));
const ease01 = (v) => {
  const x = clamp01(v);
  return x * x * (3 - 2 * x);
};
const lerp = (a, b, k) => a + (b - a) * k;

function injectDefaultStyles() {
  if (typeof document === 'undefined' || !document.head) return;
  if (document.getElementById('at-log-defaults')) return;
  const style = document.createElement('style');
  style.id = 'at-log-defaults';
  style.textContent = DEFAULT_STYLES;
  const firstLink = document.head.querySelector('link[rel="stylesheet"]');
  if (firstLink) {
    document.head.insertBefore(style, firstLink);
  } else {
    document.head.appendChild(style);
  }
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function buildEntryNode(entry, onToggle) {
  if (entry.kind === 'plan') {
    const root = el('div', 'at-log-plan');
    root.dataset.atLogEntry = entry.id;
    root.appendChild(el('span', 'at-log-tag at-plan-tag', entry.tag));
    for (const line of entry.lines) {
      root.appendChild(el('p', '', line));
    }
    return { entry, root };
  }

  if (entry.kind === 'preview') {
    const root = el('div', 'at-log-preview');
    root.dataset.atLogEntry = entry.id;
    root.dataset.state = 'waiting';
    const head = el('div', 'at-pv-head');
    head.appendChild(el('span', 'at-pv-tag', 'PREVIEW'));
    head.appendChild(el('span', 'at-pv-id', entry.previewId));
    head.appendChild(el('span', 'at-pv-meta', `${entry.edits} edits \u00b7 0 warnings`));
    const stat = el('span', 'at-pv-stat', 'waiting');
    head.appendChild(stat);
    root.appendChild(head);

    const foot = el('div', 'at-pv-foot');
    foot.appendChild(el('span', 'at-pv-desc', entry.summary));
    const btn = el('button', 'at-pv-btn', 'Accept');
    btn.type = 'button';
    btn.addEventListener('click', (ev) => {
      ev.stopPropagation();
      btn.classList.add('is-pressing');
      setTimeout(() => btn.classList.remove('is-pressing'), 180);
    });
    foot.appendChild(btn);
    root.appendChild(foot);
    return { entry, root, stat, btn };
  }

  if (entry.kind === 'summary') {
    const root = el('div', 'at-log-summary');
    root.dataset.atLogEntry = entry.id;
    root.appendChild(el('p', '', entry.body));
    root.appendChild(el('div', 'at-sum-meta', entry.meta));
    return { entry, root };
  }

  if (entry.kind === 'done') {
    const root = el('div', 'at-log-done');
    root.dataset.atLogEntry = entry.id;
    root.appendChild(el('span', 'at-done-tag', 'DONE'));
    root.appendChild(el('span', 'at-done-rule'));
    return { entry, root };
  }

  // Tool call or ACP file-edit permission row.
  const root = el('div', 'at-log-tool');
  root.dataset.atLogEntry = entry.id;
  root.dataset.state = 'pending';
  if (entry.kind === 'permission') root.classList.add('is-permission');

  const head = el('div', 'at-t-head');
  head.setAttribute('role', 'button');
  head.setAttribute('tabindex', '0');
  head.setAttribute('aria-expanded', 'false');

  head.appendChild(el('i', 'at-t-dia'));
  const caret = el('span', 'at-t-caret', '\u25b8');
  head.appendChild(caret);
  if (entry.tag) {
    head.appendChild(el('span', 'at-t-tag', entry.tag));
  }
  head.appendChild(el('span', 'at-t-cmd', entry.cmd));
  if (entry.originBadge) {
    head.appendChild(el('span', 'at-t-origin', entry.originBadge));
  }
  if (entry.argsInline) {
    head.appendChild(el('span', 'at-t-args', entry.argsInline));
  }
  const stat = el('span', 'at-t-stat', 'pending');
  head.appendChild(stat);
  root.appendChild(head);

  const res = el('div', 'at-t-res');
  res.appendChild(el('span', 'at-t-res-line', entry.resultLine));
  if (entry.detail) {
    const detailText = JSON.stringify(entry.detail, null, 2);
    res.appendChild(el('div', 'at-t-detail', detailText));
  }
  root.appendChild(res);

  let filesEl = null;
  if (Array.isArray(entry.files) && entry.files.length > 0) {
    filesEl = el('div', 'at-t-files');
    for (const f of entry.files) {
      const row = el('div', 'at-t-file');
      row.appendChild(el('span', 'at-t-fname', f.name));
      row.appendChild(el('span', 'at-t-flines', `${f.lines} lines`));
      row.appendChild(el('span', 'at-t-fdesc', f.desc));
      filesEl.appendChild(row);
    }
    root.appendChild(filesEl);
  }

  const toggle = () => {
    const nextOpen = !root.classList.contains('is-user-open');
    root.classList.toggle('is-user-open', nextOpen);
    caret.textContent = nextOpen ? '\u25be' : '\u25b8';
    head.setAttribute('aria-expanded', nextOpen ? 'true' : 'false');
    if (nextOpen && res.style.display === 'none') {
      res.style.display = '';
    }
    onToggle(root, nextOpen);
  };

  head.addEventListener('click', toggle);
  head.addEventListener('keydown', (ev) => {
    if (ev.key === 'Enter' || ev.key === ' ') {
      ev.preventDefault();
      toggle();
    }
  });

  return { entry, root, head, caret, stat, res, filesEl };
}

export function mountAgentLog(chatEl, { agStateEl = null, onLayout = null } = {}) {
  if (!chatEl) {
    return {
      update() {},
      layout() {},
    };
  }

  injectDefaultStyles();

  // Preserve or create `.at-log-track` and `.at-user` inside `chatEl`.
  let track = chatEl.querySelector('[data-at-log-track]') || chatEl.querySelector('.at-log-track');
  let userEl = chatEl.querySelector('[data-at-user]') || chatEl.querySelector('.at-user');

  // Remove any legacy 4-step reply block if present from earlier markup.
  const legacyReply = chatEl.querySelector('.at-reply');
  if (legacyReply) legacyReply.remove();

  if (!track) {
    track = el('div', 'at-log-track');
    track.dataset.atLogTrack = '';
    chatEl.prepend(track);
  }

  // Clear previously mounted log entries if re-mounted.
  for (const prev of [...track.querySelectorAll('[data-at-log-entry]')]) {
    prev.remove();
  }

  if (!userEl) {
    userEl = el('div', 'at-user', QUESTION);
    userEl.dataset.atUser = '';
  } else if (!userEl.textContent.trim()) {
    userEl.textContent = QUESTION;
  }
  if (userEl.parentElement !== track) {
    track.prepend(userEl);
  }

  // Preserve or create `.at-scrollbar > .at-sthumb`.
  let scrollbar = chatEl.querySelector('.at-scrollbar');
  let thumb = chatEl.querySelector('[data-at-sthumb]') || chatEl.querySelector('.at-sthumb');
  if (!scrollbar) {
    scrollbar = el('div', 'at-scrollbar');
    scrollbar.setAttribute('aria-hidden', 'true');
    chatEl.appendChild(scrollbar);
  }
  if (!thumb) {
    thumb = el('div', 'at-sthumb');
    thumb.dataset.atSthumb = '';
    scrollbar.appendChild(thumb);
  }

  let lastState = { sent: 1, logProgress: 1, sidebarBlend: 0, reduced: false };
  let manualFocusEl = null;
  let lastProgressAtFocus = -1;
  let lastTrackKey = '';
  let lastAgStateKey = '';

  const nodes = LOG_ENTRIES.map((entry) => ({
    ...buildEntryNode(entry, (rowEl, isOpen) => {
      manualFocusEl = isOpen ? rowEl : null;
      lastProgressAtFocus = lastState.logProgress;
      lastTrackKey = '';
      applyScroll(lastState);
      if (typeof onLayout === 'function') onLayout();
    }),
    shown: null,
    anim: 1,
    from: 1,
    to: 1,
    elapsed: 1,
    dur: entry.kind === 'preview' || entry.kind === 'summary' ? 0.36 : 0.30,
    moving: false,
  }));

  const easeOut = (t) => 1 - Math.pow(1 - t, 3);
  let animRaf = 0;
  let animLast = 0;

  function paintNodeAnim(n) {
    const v = n.anim;
    if (v <= 0.001) {
      if (n.root.style.display !== 'none') n.root.style.display = 'none';
      n.root.style.opacity = '0';
      n.root.style.transform = '';
      return;
    }
    if (n.root.style.display === 'none') n.root.style.display = '';
    n.root.style.opacity = v >= 0.999 ? '' : v.toFixed(3);
    n.root.style.transform = v >= 0.999 ? '' : `translate3d(0, ${((1 - v) * 8).toFixed(2)}px, 0)`;
  }

  function stepNodeAnims(now) {
    animRaf = 0;
    const dt = animLast ? Math.min(0.05, Math.max(0, (now - animLast) / 1000)) : 1 / 60;
    animLast = now;
    let anyMoving = false;
    for (let i = 0; i < nodes.length; i += 1) {
      const n = nodes[i];
      if (!n.moving) continue;
      n.elapsed += dt;
      const u = n.dur > 0 ? Math.min(1, n.elapsed / n.dur) : 1;
      n.anim = n.from + (n.to - n.from) * easeOut(u);
      if (u >= 1) { n.anim = n.to; n.moving = false; }
      else anyMoving = true;
      paintNodeAnim(n);
    }
    applyScroll(lastState);
    if (anyMoving) {
      animRaf = requestAnimationFrame(stepNodeAnims);
    } else {
      animLast = 0;
    }
  }

  for (const n of nodes) {
    track.appendChild(n.root);
  }

  function updateAgState({ sent, logProgress, reduced }) {
    if (!agStateEl) return;
    let mode = 'idle';
    if (reduced || logProgress >= 0.999) {
      mode = 'done';
    } else if (sent > 0.01) {
      mode = 'running';
    }
    if (mode === lastAgStateKey) return;
    lastAgStateKey = mode;

    agStateEl.classList.toggle('is-running', mode === 'running');
    if (mode === 'running') {
      agStateEl.innerHTML = '<i class="at-agdia" aria-hidden="true"></i><span>running</span>';
    } else if (mode === 'done') {
      agStateEl.textContent = 'done';
    } else {
      agStateEl.textContent = '';
    }
  }

  function applyScroll({ sent, logProgress, sidebarBlend, reduced }) {
    if (reduced) {
      if (lastTrackKey !== 'reduced') {
        lastTrackKey = 'reduced';
        track.style.transform = '';
        chatEl.classList.remove('is-scrolled');
        scrollbar.style.display = 'none';
      }
      return;
    }
    scrollbar.style.display = '';

    const vh = chatEl.clientHeight;
    if (!(vh > 0)) return;
    const sh = track.scrollHeight;
    const maxScroll = Math.max(0, sh - vh);

    let scrollPx = 0;
    if (logProgress >= 0.995 || (sidebarBlend > 0.01 && logProgress >= COMMIT_AT)) {
      scrollPx = maxScroll;
    } else if (sent > 0) {
      // Find the newest visible entry and smoothly interpolate its bottom as it reveals.
      let activeIdx = -1;
      for (let i = 0; i < nodes.length; i += 1) {
        if (logProgress >= nodes[i].entry.tStart) activeIdx = i;
      }
      if (activeIdx < 0) {
        scrollPx = 0;
      } else {
        const cur = nodes[activeIdx];
        const e = cur.entry;
        const curTop = cur.root.offsetTop;
        const curH = cur.root.offsetHeight;
        const prevBottom = activeIdx > 0
          ? nodes[activeIdx - 1].root.offsetTop + nodes[activeIdx - 1].root.offsetHeight
          : userEl.offsetTop + userEl.offsetHeight;

        const enterSpan = Math.max(0.008, Math.min(0.016, (e.tDone - e.tStart) * 0.45));
        const enterK = ease01((logProgress - e.tStart) / enterSpan);
        const headH = cur.head ? cur.head.offsetHeight : curH;
        let targetBottom = lerp(prevBottom, curTop + headH, enterK);

        if (logProgress >= e.tDone) {
          const doneK = ease01((logProgress - e.tDone) / 0.012);
          targetBottom = lerp(curTop + headH, curTop + curH, doneK);
        } else if (!cur.head) {
          targetBottom = lerp(prevBottom, curTop + curH, enterK);
        }

        scrollPx = Math.min(maxScroll, Math.max(0, targetBottom - vh + 14));
      }
    }

    // If the visitor clicked a row to inspect its JSON drawer, keep that drawer inside the viewport
    // until scroll progress moves away.
    if (manualFocusEl && manualFocusEl.classList.contains('is-user-open')) {
      if (Math.abs(logProgress - lastProgressAtFocus) > 0.025) {
        manualFocusEl = null;
      } else {
        const rowTop = manualFocusEl.offsetTop;
        const rowBottom = rowTop + manualFocusEl.offsetHeight;
        if (rowBottom > scrollPx + vh - 10) {
          scrollPx = Math.min(maxScroll, rowBottom - vh + 12);
        } else if (rowTop < scrollPx + 8) {
          scrollPx = Math.max(0, rowTop - 8);
        }
      }
    }

    scrollPx = snapOffset(track, scrollPx, vh, maxScroll);

    const railH = scrollbar.clientHeight || vh;
    const key = `${scrollPx.toFixed(1)}|${maxScroll.toFixed(1)}|${vh}|${sh}|${railH}`;
    if (key === lastTrackKey) return;
    lastTrackKey = key;

    track.style.transform = scrollPx > 0.5 ? `translate3d(0, ${(-scrollPx).toFixed(1)}px, 0)` : '';
    chatEl.classList.toggle('is-scrolled', scrollPx > 2);

    if (maxScroll <= 1) {
      thumb.style.opacity = '0';
    } else {
      const ratio = vh / Math.max(vh, sh);
      const thumbH = Math.max(24, Math.round(railH * ratio));
      const maxThumbY = Math.max(0, railH - thumbH);
      const frac = clamp01(scrollPx / maxScroll);
      thumb.style.opacity = '';
      thumb.style.height = `${thumbH}px`;
      thumb.style.transform = `translate3d(0, ${(frac * maxThumbY).toFixed(1)}px, 0)`;
    }
  }

  function update({ sent = 1, logProgress = 1, sidebarBlend = 0, reduced = false, instant = false } = {}) {
    const effSent = reduced ? 1 : clamp01(sent);
    const effLog = reduced ? 1 : clamp01(logProgress);
    const effBlend = reduced ? 1 : clamp01(sidebarBlend);
    lastState = { sent: effSent, logProgress: effLog, sidebarBlend: effBlend, reduced: Boolean(reduced) };

    // User prompt bubble.
    if (effSent <= 0.001) {
      userEl.style.display = 'none';
      userEl.style.opacity = '0';
      userEl.style.transform = '';
    } else {
      userEl.style.display = '';
      userEl.style.opacity = effSent >= 0.999 ? '' : effSent.toFixed(3);
      userEl.style.transform = effSent >= 0.999 ? '' : `translate3d(0, ${((1 - effSent) * 7).toFixed(2)}px, 0)`;
    }

    // Stream each log entry with crisp reversible ease-out card reveals.
    const snap = Boolean(reduced || instant);
    let needAnim = false;
    for (let i = 0; i < nodes.length; i += 1) {
      const n = nodes[i];
      const e = n.entry;
      const visible = reduced || effLog >= e.tStart;
      const target = visible ? 1 : 0;

      if (snap) {
        n.shown = visible;
        n.anim = n.from = n.to = target;
        n.elapsed = n.dur;
        n.moving = false;
        paintNodeAnim(n);
      } else if (n.shown !== visible || n.to !== target) {
        n.shown = visible;
        n.from = n.anim;
        n.to = target;
        n.elapsed = 0;
        n.moving = true;
        if (visible && n.root.style.display === 'none') {
          n.root.style.display = '';
          n.root.style.opacity = '0';
        }
        needAnim = true;
      }

      if (!visible && n.anim <= 0.001) continue;

      const isDone = reduced || effLog >= e.tDone;

      if (e.kind === 'tool' || e.kind === 'permission') {
        const state = isDone ? 'done' : 'running';
        if (n.root.dataset.state !== state) {
          n.root.dataset.state = state;
        }
        const statText = isDone
          ? (e.doneStat || 'done')
          : (e.runningStat || 'running');
        if (n.stat.textContent !== statText) {
          n.stat.textContent = statText;
        }
        const userOpen = n.root.classList.contains('is-user-open');
        const showRes = isDone || userOpen;
        n.res.style.display = showRes ? '' : 'none';
        if (n.filesEl) {
          n.filesEl.style.display = isDone ? '' : 'none';
        }
      } else if (e.kind === 'preview') {
        const state = isDone ? 'accepted' : 'waiting';
        if (n.root.dataset.state !== state) {
          n.root.dataset.state = state;
        }
        n.root.classList.toggle('is-accepted', isDone);
        if (n.stat.textContent !== state) {
          n.stat.textContent = state;
        }
        const pressing = !reduced && !isDone && effLog >= e.tPress;
        n.btn.classList.toggle('is-pressing', pressing);
      }
    }

    if (needAnim && !animRaf) {
      animLast = 0;
      animRaf = requestAnimationFrame(stepNodeAnims);
    }

    updateAgState(lastState);
    applyScroll(lastState);
  }

  function layout() {
    lastTrackKey = '';
    applyScroll(lastState);
  }

  // Initialize cleanly to the completed state until attribution.js scrubs it.
  update({ sent: 1, logProgress: 1, sidebarBlend: 0, reduced: false, instant: true });

  return {
    update,
    layout,
  };
}
