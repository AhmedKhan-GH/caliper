// Stable Diffusion 1.5 U-Net in the style of Caliper's MODEL 3D panel: matte slabs, 1 px edges,
// a bold frame for cross-attention, labels beside the slabs, an orientation gizmo. With a recording
// loaded (unet-data.js), each slab's top face shows its recorded activation map as a Viridis heatmap,
// one atlas tile per U-Net evaluation, and a readout shows the predicted image of that evaluation.
//
// Source: stable-diffusion-v1-5/unet/config.json (block_out_channels 320, 640, 1280, 1280;
// layers_per_block 2; three CrossAttnDownBlock2D and one DownBlock2D; one UpBlock2D and three
// CrossAttnUpBlock2D; cross_attention_dim 768), read against diffusers UNet2DConditionModel.
//
// Mapping. One slab per block, sampler and input or output tensor (18). The footprint side is
// proportional to the spatial resolution (64, 32, 16, 8) and the thickness to the channel count.
// A bold frame marks the 7 blocks that hold the 16 cross-attention transformers. Each of the 12
// skip tensors is one thin line from the slab that produced it to the up block that concatenates it.
//
// createUnetView(view) draws into an element and renders only when asked. Sections marked
// data-unet-scroll drive it from the scroll position and load the recording when they come near.
import * as THREE from 'three';

// ---- Architecture ----
// arm: L down path, M mid block, R up path. d: rank down the arm (0 at the top).
// attn: cross-attention transformers in the block. slots: skip tensors the slab sends or receives.
const PLATES = [
  { id: 'latent',  name: 'latent',           res: 64, ch: 4,    arm: 'L', d: 0, attn: 0, slots: 0, plane: true },
  { id: 'conv_in', name: 'conv_in',          res: 64, ch: 320,  arm: 'L', d: 1, attn: 0, slots: 1 },
  { id: 'down0',   name: 'down0',            res: 64, ch: 320,  arm: 'L', d: 2, attn: 2, slots: 2 },
  { id: 'ds0',     name: 'down0.downsample', res: 32, ch: 320,  arm: 'L', d: 3, attn: 0, slots: 1 },
  { id: 'down1',   name: 'down1',            res: 32, ch: 640,  arm: 'L', d: 4, attn: 2, slots: 2 },
  { id: 'ds1',     name: 'down1.downsample', res: 16, ch: 640,  arm: 'L', d: 5, attn: 0, slots: 1 },
  { id: 'down2',   name: 'down2',            res: 16, ch: 1280, arm: 'L', d: 6, attn: 2, slots: 2 },
  { id: 'ds2',     name: 'down2.downsample', res: 8,  ch: 1280, arm: 'L', d: 7, attn: 0, slots: 1 },
  { id: 'down3',   name: 'down3',            res: 8,  ch: 1280, arm: 'L', d: 8, attn: 0, slots: 2 },
  { id: 'mid',     name: 'mid',              res: 8,  ch: 1280, arm: 'M', d: 9, attn: 1, slots: 0 },
  { id: 'up0',     name: 'up0',              res: 8,  ch: 1280, arm: 'R', d: 8, attn: 0, slots: 3 },
  { id: 'us0',     name: 'up0.upsample',     res: 16, ch: 1280, arm: 'R', d: 7, attn: 0, slots: 0 },
  { id: 'up1',     name: 'up1',              res: 16, ch: 1280, arm: 'R', d: 6, attn: 3, slots: 3 },
  { id: 'us1',     name: 'up1.upsample',     res: 32, ch: 1280, arm: 'R', d: 5, attn: 0, slots: 0 },
  { id: 'up2',     name: 'up2',              res: 32, ch: 640,  arm: 'R', d: 4, attn: 3, slots: 3 },
  { id: 'us2',     name: 'up2.upsample',     res: 64, ch: 640,  arm: 'R', d: 3, attn: 0, slots: 0 },
  { id: 'up3',     name: 'up3',              res: 64, ch: 320,  arm: 'R', d: 2, attn: 3, slots: 3 },
  { id: 'out',     name: 'conv_out',         res: 64, ch: 4,    arm: 'R', d: 0, attn: 0, slots: 0, plane: true },
];
// down_block_res_samples in the order diffusers appends them; each up block pops from the end,
// so up0 ResNet 0 takes the last one. [source id, source slot, up block id, ResNet index]
const SKIPS = [
  ['conv_in', 0, 'up3', 2],
  ['down0', 0, 'up3', 1], ['down0', 1, 'up3', 0], ['ds0', 0, 'up2', 2],
  ['down1', 0, 'up2', 1], ['down1', 1, 'up2', 0], ['ds1', 0, 'up1', 2],
  ['down2', 0, 'up1', 1], ['down2', 1, 'up1', 0], ['ds2', 0, 'up0', 2],
  ['down3', 0, 'up0', 1], ['down3', 1, 'up0', 0],
];
const byId = Object.fromEntries(PLATES.map((p) => [p.id, p]));

// ---- Layout (world units) ----
const S64 = 2.6;            // footprint side at 64x64; the side is proportional to resolution
const UNIT = 0.06;          // thickness per 320 channels
const PLANE_H = 0.006;      // the 4-channel tensors
const ARM_X = 2.95;
const GAP_PACKED = 0.012, GAP_SPREAD = 0.2;
const SPACING_EL = 28;      // the highest camera elevation the exploded spacing has to clear
for (const p of PLATES) {
  p.s = S64 * (p.res / 64);
  p.h = p.plane ? PLANE_H : (p.ch / 320) * UNIT;
  p.ex = p.arm === 'L' ? -ARM_X : p.arm === 'R' ? ARM_X : 0;
}
// Exploded heights: each rank sits low enough below the one above that, seen from the camera's
// elevation, no slab hides another's top face. Both arms share the ranks, so skips stay level.
{
  const K = Math.tan(THREE.MathUtils.degToRad(SPACING_EL)) * 0.92, C = 0.12;
  const levelY = [0];
  for (let d = 0; d < 9; d++) {
    let need = 0.3;
    for (const arm of ['L', 'R', 'M']) {
      const a = PLATES.filter((p) => (p.arm === arm || p.arm === 'M') && p.d <= d).sort((u, v) => v.d - u.d)[0];
      const b = PLATES.find((p) => (p.arm === arm || (arm !== 'M' && p.arm === 'M')) && p.d === d + 1);
      if (a && b) need = Math.max(need, K * (a.s + b.s) / 2 + C + (b.h + a.h) / 2);
    }
    levelY.push(levelY[d] - need);
  }
  for (const p of PLATES) p.ey = levelY[p.d] + 3.0;
}
// Packed and spread columns keep the exploded top-to-bottom order, so no slab passes through another.
const order = [...PLATES].sort((a, b) => a.d - b.d || 'LRM'.indexOf(a.arm) - 'LRM'.indexOf(b.arm));
function column(gap, centre) {
  const total = order.reduce((s, p) => s + p.h, 0) + gap * (order.length - 1);
  let top = centre + total / 2;
  const ys = new Map();
  for (const p of order) { ys.set(p, top - p.h / 2); top -= p.h + gap; }
  return ys;
}
const packedY = column(GAP_PACKED, 0), spreadY = column(GAP_SPREAD, (PLATES[0].ey + byId.mid.ey) / 2);
for (const p of PLATES) { p.cy = packedY.get(p); p.sy = spreadY.get(p); }

const clamp01 = (x) => Math.min(1, Math.max(0, x));
const ease = (x) => { x = clamp01(x); return x * x * (3 - 2 * x); };
const lerp = (a, b, k) => a + (b - a) * k;
// Explode in two phases: the stack opens along its axis, then the arms swing out into the U.
function platePos(p, t, out) {
  const a = ease(t / 0.45);
  const u = clamp01((t - 0.45) / 0.55);
  const bx = ease(u / 0.65), by = ease((u - 0.2) / 0.8);
  return out.set(lerp(0, p.ex, bx), lerp(lerp(p.cy, p.sy, a), p.ey, by), 0);
}
const slotZ = (p, k, n) => (n <= 1 ? 0 : (k - (n - 1) / 2) * p.s * 0.3);

// ---- Looks ----
// Panel colours are sampled from the app: slab fill at the viewport tone, faint edges, a near-white
// bold frame. The edges are a step brighter than the app's because these slabs carry no data yet.
const LOOKS = {
  panel: { fillTop: 0x181715, fillSide: 0x12110f, fillA: 1, edge: 0x3d3c39, edgeA: 1, frame: 0xefece7,
    skip: 0x83827e, skipA: 0.9, leader: '#3a3834' },
  ocean: { fillTop: 0x15201f, fillSide: 0x0f1617, fillA: 0.94, edge: 0x7f8a85, edgeA: 0.8, frame: 0xefece7,
    skip: 0xc1baaa, skipA: 0.75, leader: 'rgba(193,186,170,.35)' },
};
const BRONZE = 0xb38b59;
const GZ = { disc: '#1e1d19', ring: '#393834',
  x: { ball: '#67434e', letter: '#2d121b', line: '#885a67', neg: '#7b666b' },
  y: { ball: '#5aa69f', letter: '#002922', line: '#7baaa4', neg: '#4e5857' },
  z: { ball: '#5f78a2', letter: '#00143d', line: '#586f8f', neg: '#464d53' } };

const STYLE = `
.unet-canvas { position: absolute; inset: 0; width: 100%; height: 100%; display: block; }
.unet-labels, .unet-leaders { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; overflow: visible; }
.unet-label { position: absolute; left: 0; top: 0; white-space: nowrap; font: 12px/1 "Plex Condensed", -apple-system, "Helvetica Neue", sans-serif; letter-spacing: .02em; color: #a5a4a2; }
.unet-label.is-attn { color: #d5d4d0; }
.unet-label.is-selected { color: #b38b59; }
.unet-label .tag { margin-left: .6em; letter-spacing: .06em; color: #56c6bd; }
.unet-label.is-selected .tag { color: inherit; }
.unet-gizmo { position: absolute; top: 14px; right: 18px; width: 112px; height: 112px; pointer-events: none; }
@media (max-width: 600px) { .unet-gizmo { top: 10px; right: 10px; width: 84px; height: 84px; } }
.unet-view.is-interactive { cursor: grab; touch-action: pan-y; -webkit-user-select: none; user-select: none; }
.unet-view.is-interactive[data-hover]:not([data-hover=""]) { cursor: pointer; }
.unet-view.is-dragging { cursor: grabbing; }
.unet-readout { position: absolute; bottom: 12px; padding: 7px 9px 9px; background: #181715; border: 1px solid #393836; font: 12px/1.35 "Plex Condensed", -apple-system, "Helvetica Neue", sans-serif; color: #ccc9c4; pointer-events: none; white-space: nowrap; }
.unet-readout.is-x0 { left: 12px; }
.unet-readout.is-slab { right: 12px; width: 214px; white-space: normal; }
.unet-readout[hidden] { display: none; }
.unet-readout .ro-title { color: #d5d4d0; }
.unet-readout .ro-meta { color: #83827e; }
.unet-readout canvas { display: block; margin-top: 6px; image-rendering: pixelated; background: #12110f; }
.unet-readout .ro-bar { width: 100%; height: 6px; margin-top: 6px; image-rendering: auto; }
.unet-readout canvas[hidden], .unet-readout div:empty { display: none; }
.unet-readout .ro-scale { display: flex; justify-content: space-between; gap: 12px; color: #83827e; }
.unet-cursor { position: absolute; left: 0; top: 0; pointer-events: none; opacity: 0; z-index: 4; filter: drop-shadow(0 2px 4px rgba(0, 0, 0, .65)); will-change: transform, opacity; }
@media (max-width: 600px) {
  .unet-readout { bottom: 8px; padding: 5px 7px 7px; font-size: 11px; }
  .unet-readout.is-x0 { left: 8px; width: 104px; white-space: normal; }
  .unet-readout.is-slab { right: 8px; width: auto; left: 120px; }
}
`;

const OVER = { transparent: true, depthTest: false, depthWrite: false, blending: THREE.CustomBlending,
  blendEquation: THREE.AddEquation, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor,
  blendSrcAlpha: THREE.OneFactor, blendDstAlpha: THREE.OneMinusSrcAlphaFactor };
const rgb = (hex) => [((hex >> 16) & 255) / 255, ((hex >> 8) & 255) / 255, (hex & 255) / 255];

// Lines: screen-space ribbons with a fixed CSS-pixel width and an antialiased edge.
const LINE_VERT = /* glsl */`
in vec3 iA;
in vec3 iB;
in vec4 iCol;
in float iW;
uniform vec2 uRes;
uniform float uDpr;
out vec4 vCol;
out float vSide;
out float vHalf;
void main() {
  vec4 ca = projectionMatrix * viewMatrix * modelMatrix * vec4(iA, 1.0);
  vec4 cb = projectionMatrix * viewMatrix * modelMatrix * vec4(iB, 1.0);
  vec2 sa = ca.xy / ca.w * 0.5 * uRes, sb = cb.xy / cb.w * 0.5 * uRes;
  vec2 dir = sb - sa;
  float len = length(dir);
  dir = len > 1e-4 ? dir / len : vec2(1.0, 0.0);
  vec2 n = vec2(-dir.y, dir.x);
  float w = max(iW * uDpr, 1.0);
  float hw = w * 0.5 + 1.0;
  vec4 c = mix(ca, cb, position.x);
  vec2 off = n * position.y * hw + dir * (position.x * 2.0 - 1.0) * w * 0.5;
  c.xy += off / (0.5 * uRes) * c.w;
  gl_Position = c;
  vSide = position.y * hw;
  vHalf = w * 0.5;
  vCol = vec4(iCol.rgb, iCol.a * min(1.0, iW * uDpr));
}`;
const LINE_FRAG = /* glsl */`
in vec4 vCol;
in float vSide;
in float vHalf;
layout(location = 0) out highp vec4 fragColor;
void main() {
  float a = vCol.a * clamp(vHalf + 0.5 - abs(vSide), 0.0, 1.0);
  fragColor = vec4(vCol.rgb * a, a);
}`;
// Slab bodies: one flat colour for the top face and one for the sides, like the app.
const FILL_VERT = /* glsl */`
out float vTop;
void main() {
  vTop = step(0.5, normal.y);
  gl_Position = projectionMatrix * viewMatrix * modelMatrix * vec4(position, 1.0);
}`;
const FILL_FRAG = /* glsl */`
in float vTop;
uniform vec3 uTop, uSide;
uniform float uA;
layout(location = 0) out highp vec4 fragColor;
void main() {
  fragColor = vec4(mix(uSide, uTop, vTop) * uA, uA);
}`;

// Heatmaps: the slab's atlas tile for the current evaluation, one texel per spatial cell (nearest),
// through the Viridis lookup table. Row 0 of the map lies along the far edge of the top face.
const HEAT_VERT = /* glsl */`
out vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = projectionMatrix * viewMatrix * modelMatrix * vec4(position, 1.0);
}`;
const HEAT_FRAG = /* glsl */`
precision highp float;
in vec2 vUv;
uniform sampler2D uAtlas;
uniform sampler2D uLut;
uniform ivec2 uOrigin;
uniform float uRes;
layout(location = 0) out highp vec4 fragColor;
void main() {
  ivec2 p = ivec2(clamp(floor(vec2(vUv.x, 1.0 - vUv.y) * uRes), 0.0, uRes - 1.0));
  float code = texelFetch(uAtlas, uOrigin + p, 0).r;
  fragColor = vec4(texelFetch(uLut, ivec2(int(code * 255.0 + 0.5), 0), 0).rgb, 1.0);
}`;

const SEG = (() => {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array([0, -1, 0, 1, -1, 0, 1, 1, 0, 0, 1, 0]), 3));
  g.setIndex([0, 1, 2, 0, 2, 3]);
  return g;
})();

// Draws the model into `view`. Nothing renders until render() is called.
// Options: look 'panel' | 'ocean', labels (shown when the view is at least 600 px wide), select (a slab id,
// bronze), interactive (drag to orbit, hover and click a slab), onRequest (called when an interaction
// needs a new frame; the default renders on the next animation frame).
export function createUnetView(view, { look = 'panel', labels = true, select = '', interactive = true, onRequest = null } = {}) {
  if (!document.getElementById('unet-style')) {
    const s = document.createElement('style');
    s.id = 'unet-style';
    s.textContent = STYLE;
    document.head.append(s);
  }
  const L = LOOKS[look] || LOOKS.panel;
  const canvas = document.createElement('canvas');
  canvas.className = 'unet-canvas';
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('class', 'unet-leaders');
  svg.setAttribute('aria-hidden', 'true');
  const labelsEl = document.createElement('div');
  labelsEl.className = 'unet-labels';
  labelsEl.setAttribute('aria-hidden', 'true');
  const gizmo = document.createElement('canvas');
  gizmo.className = 'unet-gizmo';
  gizmo.setAttribute('aria-hidden', 'true');
  // Readouts: the predicted image of the current evaluation, and the hovered or pinned slab.
  const x0Box = document.createElement('div');
  x0Box.className = 'unet-readout is-x0';
  x0Box.innerHTML = '<div class="ro-title">Predicted image</div><div class="ro-meta">loading</div><canvas></canvas>';
  const slabBox = document.createElement('div');
  slabBox.className = 'unet-readout is-slab';
  slabBox.hidden = true;
  slabBox.innerHTML = '<div class="ro-title"></div><div class="ro-meta"></div><canvas class="ro-map"></canvas><div class="ro-meta ro-range"></div><canvas class="ro-bar" width="256" height="1"></canvas><div class="ro-scale"><span></span><span></span></div><div class="ro-meta ro-clip"></div><div class="ro-meta ro-hint"></div>';
  const cursorEl = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  cursorEl.setAttribute('class', 'unet-cursor');
  cursorEl.setAttribute('viewBox', '0 0 18 22');
  cursorEl.setAttribute('width', '16');
  cursorEl.setAttribute('height', '20');
  cursorEl.setAttribute('aria-hidden', 'true');
  cursorEl.innerHTML = '<path d="M2 1.5l12.5 10.2-5.4.7 3.1 6.4-2.4 1.2-3.1-6.4-4.7 3.8z" fill="#e8e0d0" stroke="#12110f" stroke-width="1.4" stroke-linejoin="round"/>';
  x0Box.hidden = true;
  view.append(canvas, svg, labelsEl, gizmo, x0Box, slabBox, cursorEl);

  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, premultipliedAlpha: true, powerPreference: 'low-power' });
  const DPR = Math.min(window.devicePixelRatio || 1, 2);
  renderer.setPixelRatio(DPR);
  renderer.setClearColor(0x000000, 0);
  const scene = new THREE.Scene();
  const FOV = 24;
  const camera = new THREE.PerspectiveCamera(FOV, 1, 0.1, 200);
  const U = { uRes: { value: new THREE.Vector2(1, 1) }, uDpr: { value: DPR } };

  function lineBatch(cap) {
    const g = new THREE.InstancedBufferGeometry();
    g.index = SEG.index; g.setAttribute('position', SEG.getAttribute('position'));
    const A = new Float32Array(cap * 3), B = new Float32Array(cap * 3), C = new Float32Array(cap * 4), Wd = new Float32Array(cap);
    const attrs = [new THREE.InstancedBufferAttribute(A, 3), new THREE.InstancedBufferAttribute(B, 3),
      new THREE.InstancedBufferAttribute(C, 4), new THREE.InstancedBufferAttribute(Wd, 1)];
    attrs.forEach((a) => a.setUsage(THREE.DynamicDrawUsage));
    g.setAttribute('iA', attrs[0]); g.setAttribute('iB', attrs[1]); g.setAttribute('iCol', attrs[2]); g.setAttribute('iW', attrs[3]);
    g.instanceCount = 0;
    const mesh = new THREE.Mesh(g, new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, uniforms: U, vertexShader: LINE_VERT, fragmentShader: LINE_FRAG, ...OVER }));
    mesh.frustumCulled = false;
    let n = 0;
    return {
      mesh,
      reset() { n = 0; },
      add(a, b, hex, alpha, w) {
        if (n >= cap) return;
        const c = rgb(hex);
        A.set([a.x, a.y, a.z], n * 3); B.set([b.x, b.y, b.z], n * 3); C.set([c[0], c[1], c[2], alpha], n * 4); Wd[n] = w; n++;
      },
      commit() { g.instanceCount = n; attrs.forEach((a) => { a.needsUpdate = true; }); },
    };
  }

  // Slabs. Each holds its own copy of the plate's position, so two views never share state.
  const fillUniforms = { uTop: { value: new THREE.Vector3(...rgb(L.fillTop)) }, uSide: { value: new THREE.Vector3(...rgb(L.fillSide)) }, uA: { value: L.fillA } };
  const slabs = PLATES.map((p) => {
    const group = new THREE.Group();
    const fill = new THREE.Mesh(new THREE.BoxGeometry(p.s, p.h, p.s), new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3, uniforms: fillUniforms, vertexShader: FILL_VERT, fragmentShader: FILL_FRAG, side: THREE.FrontSide, ...OVER,
    }));
    fill.frustumCulled = false;
    const lb = lineBatch(16);
    const hs = p.s / 2, hh = p.h / 2;
    const v = (x, y, z) => new THREE.Vector3(x, y, z);
    const top = [v(-hs, hh, -hs), v(hs, hh, -hs), v(hs, hh, hs), v(-hs, hh, hs)];
    const bot = top.map((q) => v(q.x, -hh, q.z));
    const selected = p.id === select;
    const edge = selected ? BRONZE : L.edge;
    for (let i = 0; i < 4; i++) {
      if (!p.plane) { lb.add(bot[i], bot[(i + 1) % 4], edge, L.edgeA * 0.7, 1); lb.add(top[i], bot[i], edge, L.edgeA, 1); }
    }
    // Top outline: bold for the blocks with cross-attention, bronze when selected.
    const bold = p.attn > 0 || selected;
    for (let i = 0; i < 4; i++) lb.add(top[i], top[(i + 1) % 4], selected ? BRONZE : p.attn ? L.frame : edge, bold ? 1 : L.edgeA, p.attn ? 1.6 : 1);
    lb.commit();
    // The heatmap lies just above the top face and stays hidden until a recording arrives.
    const heat = new THREE.Mesh(new THREE.PlaneGeometry(p.s, p.s).rotateX(-Math.PI / 2), new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3, vertexShader: HEAT_VERT, fragmentShader: HEAT_FRAG, ...OVER,
      uniforms: { uAtlas: { value: null }, uLut: { value: null }, uOrigin: { value: new THREE.Vector2() }, uRes: { value: p.res } },
    }));
    heat.position.y = hh + 0.001;
    heat.visible = false;
    heat.frustumCulled = false;
    group.add(fill, heat, lb.mesh);
    scene.add(group);
    return { p, group, fill, heat, lines: lb.mesh };
  });
  const slabOf = Object.fromEntries(slabs.map((s) => [s.p.id, s]));

  const skips = lineBatch(SKIPS.length);
  skips.mesh.renderOrder = 1000;
  // The hovered and the pinned slab get a bronze outline, Caliper's mark for a selection.
  const highlight = lineBatch(8);
  highlight.mesh.renderOrder = 1001;
  scene.add(skips.mesh, highlight.mesh);

  let laidT = -1;
  function layout(t) {
    if (t === laidT) return;
    laidT = t;
    for (const s of slabs) platePos(s.p, t, s.group.position);
    // Painter's order: lower slabs first, so the slabs above cover them.
    [...slabs].sort((a, b) => a.group.position.y - b.group.position.y).forEach((s, i) => {
      s.fill.renderOrder = i * 3;
      s.heat.renderOrder = i * 3 + 1;
      s.lines.renderOrder = i * 3 + 2;
    });
    // Skip lines: inner edge of the source slab to inner edge of the up block, one per tensor.
    skips.reset();
    const sA = L.skipA * ease((t - 0.55) / 0.3);
    if (sA > 0.001) {
      for (const [src, si, dst, di] of SKIPS) {
        const a = slabOf[src], b = slabOf[dst];
        const pa = a.group.position, pb = b.group.position;
        skips.add(new THREE.Vector3(pa.x + a.p.s / 2, pa.y, slotZ(a.p, si, a.p.slots)), new THREE.Vector3(pb.x - b.p.s / 2, pb.y, slotZ(b.p, di, b.p.slots)), L.skip, sA, 1);
      }
    }
    skips.commit();
  }

  // ---- Camera: fit the slabs at the given angle, leaving room for labels ----
  const target = new THREE.Vector3();
  const dirTo = (az, el) => new THREE.Vector3(Math.cos(el) * Math.sin(az), Math.sin(el), Math.cos(el) * Math.cos(az));
  const fitPts = PLATES.flatMap(() => Array.from({ length: 8 }, () => new THREE.Vector3()));
  function placeCamera(t, az, el, withLabels, lift, band) {
    let n = 0;
    for (const s of slabs) {
      const c = s.group.position, r = s.p.s / 2;
      for (const sx of [-1, 1]) for (const sy of [-1, 1]) for (const sz of [-1, 1]) fitPts[n++].set(c.x + sx * r, c.y + sy * s.p.h / 2, c.z + sz * r);
    }
    const back = dirTo(az, el);
    const right = new THREE.Vector3().crossVectors(back.clone().negate(), new THREE.Vector3(0, 1, 0)).normalize();
    const up = new THREE.Vector3().crossVectors(right, back.clone().negate());
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity, zs = 0;
    for (const q of fitPts) {
      const x = q.dot(right), y = q.dot(up);
      x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); zs += q.dot(back);
    }
    const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, cz = zs / fitPts.length;
    const tanV = Math.tan(THREE.MathUtils.degToRad(FOV / 2)), tanH = tanV * camera.aspect;
    // The label columns need about LABEL_ROOM pixels on each side. A lifted view (the first screen,
    // where only the top of the panel shows) draws the model smaller.
    const LABEL_ROOM = 230;
    const shrink = lerp(1, 0.45, lift);
    const mw = (withLabels ? Math.min(0.9, Math.max(0.35, (W / 2 - LABEL_ROOM) / (W / 2))) : 0.9) * shrink, mh = 0.86 * shrink * band;
    let dist = 0;
    for (const q of fitPts) {
      const dz = q.dot(back) - cz;
      dist = Math.max(dist, Math.abs(q.dot(right) - cx) / (tanH * mw) + dz, Math.abs(q.dot(up) - cy) / (tanV * mh) + dz);
    }
    target.copy(right.multiplyScalar(cx).add(up.multiplyScalar(cy)).add(back.multiplyScalar(cz)));
    camera.position.copy(target).addScaledVector(dirTo(az, el), dist);
    camera.lookAt(target);
    camera.updateMatrixWorld();
  }

  // ---- Labels beside the slabs, in two columns with thin leaders, like the app's layer list ----
  const proj = new THREE.Vector3();
  let W = 1, H = 1;
  const toScreen = (v) => { proj.copy(v).project(camera); return { x: ((proj.x + 1) / 2) * W, y: ((1 - proj.y) / 2) * H }; };
  const labelItems = [];
  if (labels) {
    for (const s of slabs) {
      const p = s.p;
      const e = document.createElement('div');
      e.className = 'unet-label' + (p.attn ? ' is-attn' : '') + (p.id === select ? ' is-selected' : '');
      e.innerHTML = `${p.name} · ${p.res}×${p.res} · ${p.ch}${p.attn ? `<span class="tag">ATTN ×${p.attn}</span>` : ''}`;
      labelsEl.append(e);
      const line = document.createElementNS('http://www.w3.org/2000/svg', 'polyline');
      line.setAttribute('fill', 'none');
      line.setAttribute('stroke', L.leader);
      line.setAttribute('stroke-width', '1');
      svg.append(line);
      labelItems.push({ s, e, line, w: 0 });
    }
  }
  const corner = [[-1, -1], [1, -1], [1, 1], [-1, 1]];
  function placeLabels(t, show) {
    labelsEl.style.display = svg.style.display = show ? '' : 'none';
    labelsEl.style.opacity = svg.style.opacity = state.labelAlpha;
    if (!show) return;
    const cols = { L: [], R: [] };
    let mid = null;
    for (const it of labelItems) {
      const id = it.s.p.id;
      it.e.classList.toggle('is-selected', id === select || id === hover || id === pinned);
      const c = it.s.group.position, hs = it.s.p.s / 2;
      const pts = corner.map(([x, z]) => toScreen(new THREE.Vector3(c.x + x * hs, c.y, c.z + z * hs)));
      if (it.s.p.arm === 'M' && t >= 0.6) {
        // The mid block, once it hangs alone at the bottom, takes its label below it.
        const low = corner.map(([x, z]) => toScreen(new THREE.Vector3(c.x + x * hs, c.y - it.s.p.h / 2, c.z + z * hs))).reduce((m, q) => (q.y > m.y ? q : m));
        mid = { it, a: low };
        continue;
      }
      // Slabs left of centre label to the left; the packed stack and the up path label to the right.
      const side = c.x < -0.4 ? 'L' : 'R';
      const a = side === 'L' ? pts.reduce((m, q) => (q.x < m.x ? q : m)) : pts.reduce((m, q) => (q.x > m.x ? q : m));
      cols[side].push({ it, a });
    }
    const gap = 15;
    // The right column starts below the gizmo where the two would meet.
    const gzLeft = gizmo.offsetLeft, gzBottom = gizmo.offsetTop + gizmo.offsetHeight + 12;
    for (const side of ['L', 'R']) {
      const list = cols[side].sort((u, v) => u.a.y - v.a.y);
      if (!list.length) continue;
      const xs = list.map((u) => u.a.x);
      const colX = side === 'L' ? Math.min(...xs) - 34 : Math.max(...xs) + 34;
      let y = -Infinity;
      if (side === 'R' && colX + 200 > gzLeft) y = gzBottom - gap;
      for (const u of list) { u.y = Math.max(u.a.y, y + gap); y = u.y; }
      // Then up from the floor, so only the labels that would cross it move.
      let floor = H - labelFloor;
      for (let i = list.length - 1; i >= 0; i--) { list[i].y = Math.min(list[i].y, floor); floor = list[i].y - gap; }
      for (const u of list) {
        const e = u.it.e;
        if (!u.it.w) u.it.w = e.offsetWidth;
        const x = side === 'L' ? colX - 6 - u.it.w : colX + 6;
        e.style.transform = `translate(${x}px, ${u.y - 6}px)`;
        const knee = side === 'L' ? colX + 14 : colX - 14;
        u.it.line.setAttribute('points', `${u.a.x + (side === 'L' ? -4 : 4)},${u.a.y} ${knee},${u.y} ${colX},${u.y}`);
      }
    }
    if (mid) {
      if (!mid.it.w) mid.it.w = mid.it.e.offsetWidth;
      mid.it.e.style.transform = `translate(${mid.a.x - mid.it.w / 2}px, ${mid.a.y + 14}px)`;
      mid.it.line.setAttribute('points', '');
    }
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  }

  // ---- Orientation gizmo, drawn like the app's: a disc, coloured axis balls, hollow negatives ----
  const axes = [['X', new THREE.Vector3(1, 0, 0), GZ.x], ['Y', new THREE.Vector3(0, 1, 0), GZ.y], ['Z', new THREE.Vector3(0, 0, 1), GZ.z]];
  function drawGizmo() {
    const size = gizmo.clientWidth;
    if (!size) return;
    const k = size / 112, r = 52 * k, ball = 8.5 * k;
    if (gizmo.width !== Math.round(size * DPR)) { gizmo.width = gizmo.height = Math.round(size * DPR); }
    const g = gizmo.getContext('2d');
    g.setTransform(DPR, 0, 0, DPR, 0, 0);
    g.clearRect(0, 0, size, size);
    const cx = size / 2, cy = size / 2;
    g.beginPath(); g.arc(cx, cy, r, 0, Math.PI * 2);
    g.fillStyle = look === 'panel' ? GZ.disc : 'rgba(18,17,15,.55)'; g.fill();
    g.lineWidth = 1; g.strokeStyle = GZ.ring; g.stroke();
    const items = [];
    for (const [n, v, col] of axes) {
      const d = v.clone().transformDirection(camera.matrixWorldInverse);
      items.push({ n, col, x: d.x, y: d.y, z: d.z, pos: true }, { n, col, x: -d.x, y: -d.y, z: -d.z, pos: false });
    }
    items.sort((a, b) => a.z - b.z);
    const len = r - ball - 4 * k;
    for (const it of items) {
      const px = cx + it.x * len, py = cy - it.y * len;
      if (it.pos) {
        g.beginPath(); g.moveTo(cx, cy); g.lineTo(px, py); g.strokeStyle = it.col.line; g.lineWidth = 1.2; g.stroke();
        g.beginPath(); g.arc(px, py, ball, 0, Math.PI * 2); g.fillStyle = it.col.ball; g.fill();
        g.fillStyle = it.col.letter; g.font = `${Math.round(10 * k)}px "Plex Condensed", sans-serif`; g.textAlign = 'center'; g.textBaseline = 'middle';
        g.fillText(it.n, px, py + 0.5);
      } else {
        g.beginPath(); g.arc(px, py, 5.5 * k, 0, Math.PI * 2); g.fillStyle = GZ.disc; g.fill();
        g.strokeStyle = it.col.neg; g.lineWidth = 1.2; g.stroke();
      }
    }
  }

  // ---- Recording: heatmap textures, the predicted image, the slab readout ----
  let rec = null, lut = null;
  const x0Canvas = x0Box.querySelector('canvas');
  const x0Meta = x0Box.querySelector('.ro-meta');
  const x0Title = x0Box.querySelector('.ro-title');
  const mapCanvas = slabBox.querySelector('.ro-map');
  const barCanvas = slabBox.querySelector('.ro-bar');
  function setRecording(r, viridisRgba) {
    rec = r;
    lut = new THREE.DataTexture(viridisRgba, 256, 1, THREE.RGBAFormat, THREE.UnsignedByteType);
    lut.magFilter = lut.minFilter = THREE.NearestFilter;
    lut.needsUpdate = true;
    for (const s of slabs) {
      const d = rec.slabs.get(s.p.id);
      if (!d) continue;
      const tex = new THREE.DataTexture(d.codes, d.width, d.height, THREE.RedFormat, THREE.UnsignedByteType);
      tex.magFilter = tex.minFilter = THREE.NearestFilter;
      tex.generateMipmaps = false;
      tex.unpackAlignment = 1;
      tex.needsUpdate = true;
      s.heat.material.uniforms.uAtlas.value = tex;
      s.heat.material.uniforms.uLut.value = lut;
      s.heat.visible = true;
    }
    const bar = barCanvas.getContext('2d');
    const img = bar.createImageData(256, 1);
    img.data.set(viridisRgba);
    bar.putImageData(img, 0, 0);
    shownStep = -1;
    shownSlab = '';
  }
  const fmt = (v) => (Math.abs(v) >= 100 ? v.toFixed(1) : Math.abs(v) >= 10 ? v.toFixed(2) : v.toFixed(3));
  const ordinal = (n) => `${n}${n % 10 === 1 && n % 100 !== 11 ? 'st' : n % 10 === 2 && n % 100 !== 12 ? 'nd' : n % 10 === 3 && n % 100 !== 13 ? 'rd' : 'th'}`;
  function stepLabel(i) {
    const st = rec.steps[i];
    return { title: `Predicted image · step ${st.inference_step} / ${rec.requestedSteps}`,
      meta: `evaluation ${st.evaluation} / ${rec.frameCount} · t = ${st.timestep}${st.startup_correction ? ' · startup correction' : ''}` };
  }
  let shownStep = -1, shownSlab = '', shownSize = 0;
  function drawReadouts(step, small) {
    x0Box.hidden = false;
    const x0Size = small ? 88 : 128;
    if (!rec) {
      x0Canvas.style.width = x0Canvas.style.height = `${x0Size}px`;
      return;
    }
    if (!rec.x0) {
      // The slabs arrive before the predicted-image atlas; the readout waits for it.
      x0Canvas.style.width = x0Canvas.style.height = `${x0Size}px`;
    } else if (step !== shownStep || shownSize !== x0Size) {
      const l = stepLabel(step);
      x0Title.textContent = l.title;
      x0Meta.textContent = l.meta;
      const px = Math.round(x0Size * DPR);
      if (x0Canvas.width !== px) { x0Canvas.width = x0Canvas.height = px; }
      x0Canvas.style.width = x0Canvas.style.height = `${x0Size}px`;
      const g = x0Canvas.getContext('2d');
      g.imageSmoothingEnabled = true;
      g.imageSmoothingQuality = 'high';
      const [sx, sy, sw, sh] = rec.x0Tile(step);
      g.drawImage(rec.x0, sx, sy, sw, sh, 0, 0, px, px);
    }
    const id = pinned || hover;
    const key = `${id}|${step}|${pinned ? 1 : 0}|${small ? 1 : 0}`;
    if (key !== shownSlab) {
      shownSlab = key;
      const d = id && rec.slabs.get(id);
      slabBox.hidden = !d;
      if (d) {
        const [lo, hi, loClip, hiClip] = rec.stepRange(id, step);
        const st = rec.steps[step];
        slabBox.querySelector('.ro-title').textContent = `${d.name} · ${d.res}×${d.res} · ${d.channels} channels`;
        slabBox.querySelector('.ro-meta').textContent = `Channel L2 norm · step ${st.inference_step} / ${rec.requestedSteps}`;
        // With a percentile scale, codes at either end stand for every value beyond it.
        slabBox.querySelector('.ro-range').textContent = `This step ${loClip ? '≤ ' : ''}${fmt(lo)} to ${hiClip ? '≥ ' : ''}${fmt(hi)}`;
        const [a, b] = slabBox.querySelectorAll('.ro-scale span');
        a.textContent = fmt(d.range[0]); b.textContent = fmt(d.range[1]);
        slabBox.querySelector('.ro-clip').textContent = d.percentiles
          ? `Scale clipped at ${ordinal(Math.round(d.percentiles[0]))}–${ordinal(Math.round(d.percentiles[1]))} percentile · data ${fmt(d.dataRange[0])} to ${fmt(d.dataRange[1])}`
          : '';
        slabBox.querySelector('.ro-hint').textContent = pinned ? (small ? 'Tap the slab again to release' : 'Click again or press Esc to release') : '';
        mapCanvas.hidden = !pinned;
        if (pinned) {
          // The pinned slab's map at its real resolution, enlarged with square cells.
          const size = small ? 112 : 176;
          mapCanvas.width = mapCanvas.height = d.res;
          mapCanvas.style.width = mapCanvas.style.height = `${size}px`;
          const g = mapCanvas.getContext('2d');
          const img = g.createImageData(d.res, d.res);
          const [ox, oy] = rec.tileOrigin(id, step);
          for (let y = 0; y < d.res; y++) {
            for (let x = 0; x < d.res; x++) {
              const code = d.codes[(oy + y) * d.width + ox + x];
              img.data.set(lut.image.data.subarray(code * 4, code * 4 + 4), (y * d.res + x) * 4);
            }
          }
          g.putImageData(img, 0, 0);
        }
        barCanvas.style.width = '100%';
      }
    }
    shownStep = step;
    shownSize = x0Size;
  }

  // ---- Interaction: drag orbits, hover marks a slab, click or tap pins it ----
  let hover = '', pinned = '', dragAz = 0, dragEl = 0, mouse = null, dragging = false;
  let scriptedId = '', scriptedK = 0, scriptedReduced = false, scriptedDone = false, scriptedReversing = false, userOverride = false, lastCursorKey = '';
  const request = () => { if (onRequest) onRequest(); else requestAnimationFrame(render); };
  function hideCursor() {
    if (lastCursorKey !== 'off') {
      lastCursorKey = 'off';
      cursorEl.style.opacity = '0';
    }
  }
  function takeUserControl() {
    if (!userOverride) {
      userOverride = true;
      hideCursor();
    }
  }
  function setScriptedClick(id, k, { isReduced = false, active = true } = {}) {
    if (userOverride) { hideCursor(); return; }
    scriptedId = id || '';
    scriptedK = clamp01(k);
    scriptedReduced = Boolean(isReduced);
    if (active) {
      scriptedReversing = false;
      if (scriptedK >= 0.999) scriptedDone = true;
    } else {
      if (scriptedDone) scriptedReversing = true;
      if (scriptedK <= 0.001) { scriptedDone = false; scriptedReversing = false; }
    }
    const wantPin = scriptedId && (scriptedReduced || scriptedK >= 0.60) ? scriptedId : '';
    if (wantPin !== pinned) {
      pinned = wantPin;
      view.dataset.pinned = pinned;
      shownSlab = '';
    }
  }
  function resetUserOverride() {
    userOverride = false;
  }
  // The browser may drop the GPU context, for example in a background tab or after a Back navigation in Safari.
  // The renderer re-uploads its textures and geometry when the context returns, and this draws the view again.
  canvas.addEventListener('webglcontextlost', (e) => e.preventDefault());
  canvas.addEventListener('webglcontextrestored', () => { shownStep = -1; shownSlab = ''; request(); });
  window.addEventListener('pageshow', (e) => { if (e.persisted) { shownStep = -1; shownSlab = ''; resize(); request(); } });
  const ray = new THREE.Raycaster();
  const ndc = new THREE.Vector2();
  function slabAt(clientX, clientY) {
    const r = view.getBoundingClientRect();
    ndc.set(((clientX - r.left) / r.width) * 2 - 1, -((clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(ndc, camera);
    const hit = ray.intersectObjects(slabs.map((s) => s.fill), false)[0];
    return hit ? slabs.find((s) => s.fill === hit.object).p.id : '';
  }
  function setHover(id) {
    if (id === hover) return;
    hover = id;
    view.dataset.hover = id;
    request();
  }
  function setPinned(id) {
    pinned = id;
    view.dataset.pinned = id;
    request();
  }
  if (interactive) {
    view.classList.add('is-interactive');
    let down = null;
    view.addEventListener('pointerdown', (e) => {
      if (e.button !== 0) return;
      takeUserControl();
      down = { x: e.clientX, y: e.clientY, az: dragAz, el: dragEl, moved: false, id: e.pointerId, touch: e.pointerType !== 'mouse' };
    });
    view.addEventListener('pointermove', (e) => {
      if (down && down.id === e.pointerId) {
        const dx = e.clientX - down.x, dy = e.clientY - down.y;
        if (!down.moved && Math.hypot(dx, dy) > 5) {
          down.moved = true;
          dragging = true;
          view.classList.add('is-dragging');
          try { view.setPointerCapture(e.pointerId); } catch (err) { /* the pointer may already be gone */ }
          setHover('');
        }
        if (down.moved) {
          // Touch drags turn the model only around the vertical axis; vertical swipes scroll the page.
          dragAz = down.az - dx * 0.35;
          if (!down.touch) dragEl = Math.max(-24, Math.min(40, down.el + dy * 0.25));
          request();
        }
        return;
      }
      if (e.pointerType === 'mouse') {
        mouse = { x: e.clientX, y: e.clientY };
        setHover(slabAt(e.clientX, e.clientY));
      }
    });
    const end = (e) => {
      if (!down || down.id !== e.pointerId) return;
      const click = !down.moved && e.type === 'pointerup';
      down = null;
      dragging = false;
      view.classList.remove('is-dragging');
      if (click) {
        const id = slabAt(e.clientX, e.clientY);
        setPinned(id && id !== pinned ? id : '');
      }
    };
    view.addEventListener('pointerup', end);
    view.addEventListener('pointercancel', end);
    view.addEventListener('pointerleave', (e) => { if (e.pointerType === 'mouse') { mouse = null; if (!down) setHover(''); } });
    document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && pinned) { takeUserControl(); setPinned(''); } });
  }

  // ---- State, sizing, rendering ----
  const state = { t: 0, az: -20, el: 30, lift: 0, labelAlpha: 1, step: 0 };
  function set(next) { Object.assign(state, next); }
  let labelFloor = 20;
  function resize() {
    W = view.clientWidth; H = view.clientHeight;
    if (!W || !H) return false;
    // On a wide screen the stage column is zoomed (site.css), so the canvas shows larger than its CSS size.
    renderer.setPixelRatio(Math.min(3, DPR * (view.currentCSSZoom || 1)));
    renderer.setSize(W, H, false);
    U.uRes.value.copy(renderer.getDrawingBufferSize(new THREE.Vector2()));
    camera.aspect = W / H;
    for (const it of labelItems) it.w = 0;
    shownSlab = '';
    return true;
  }
  function render() {
    if (!W || !H) return;
    const { t, lift } = state;
    const step = rec ? Math.max(0, Math.min(rec.frameCount - 1, state.step)) : 0;
    const small = W < 600;
    drawReadouts(step, small);
    // The predicted-image readout sits in the bottom-left corner. The labels stay above it. On a wide view
    // the model only keeps clear of its upper part, because the U's lower slabs hang to the right of it;
    // on a narrow view, with no labels, the model stays above the whole readout.
    const readout = x0Box.offsetHeight + (small ? 16 : 24);
    labelFloor = readout + 8;
    const reserve = small ? readout : readout * 0.4;
    const az = THREE.MathUtils.degToRad(state.az + dragAz);
    const el = THREE.MathUtils.degToRad(Math.max(6, Math.min(80, state.el + dragEl)));
    const show = labels && !small;
    layout(t);
    for (const s of slabs) {
      if (!s.heat.visible) continue;
      const [ox, oy] = rec.tileOrigin(s.p.id, step);
      s.heat.material.uniforms.uOrigin.value.set(ox, oy);
    }
    const band = (H - reserve * (1 - lift)) / H;
    placeCamera(t, az, el, show, lift, band);
    // lift moves the framing up until the top of the model sits just inside the top of the view,
    // where the first screen shows it; otherwise the model is centred above the readout band.
    camera.clearViewOffset();
    camera.updateProjectionMatrix();
    let shift = (1 - lift) * reserve / 2;
    if (lift > 0) {
      let top = Infinity;
      for (const q of fitPts) top = Math.min(top, toScreen(q).y);
      shift += lift * (top - 24);
    }
    camera.setViewOffset(W, H, 0, shift, W, H);
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld();
    // When scrolling moves the model under a resting mouse, the slab under it changes too.
    if (mouse && !dragging) {
      scene.updateMatrixWorld();
      const id = slabAt(mouse.x, mouse.y);
      if (id !== hover) { hover = id; view.dataset.hover = id; drawReadouts(step, small); }
    }
    highlight.reset();
    const scriptHover = (!userOverride && !scriptedReduced && !scriptedReversing && scriptedId && scriptedK >= 0.44 && scriptedK < 0.60) ? scriptedId : '';
    for (const id of new Set([hover, pinned, scriptHover].filter(Boolean))) {
      const s = slabs.find((q) => q.p.id === id), c = s.group.position, hs = s.p.s / 2, y = c.y + s.p.h / 2;
      const q = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([x, z]) => new THREE.Vector3(c.x + x * hs, y, c.z + z * hs));
      for (let i = 0; i < 4; i++) highlight.add(q[i], q[(i + 1) % 4], BRONZE, 1, 1.8);
    }
    highlight.commit();
    renderer.render(scene, camera);
    placeLabels(t, show);
    drawGizmo();
    if (userOverride || scriptedReduced || scriptedReversing || !scriptedId || scriptedK <= 0.001 || scriptedK >= 0.999) {
      hideCursor();
    } else {
      const targetSlab = slabOf[scriptedId];
      if (!targetSlab) {
        hideCursor();
      } else {
        const c = targetSlab.group.position;
        const pt = toScreen(new THREE.Vector3(c.x, c.y + targetSlab.p.h / 2, c.z));
        const tipX = pt.x - 2;
        const tipY = pt.y - 1.5;
        let cx = tipX;
        let cy = tipY;
        let op = 1;
        let sc = 1;
        if (scriptedK < 0.50) {
          const u = clamp01(scriptedK / 0.50);
          const ek = 1 - Math.pow(1 - u, 3);
          cx = lerp(tipX + 66, tipX, ek);
          cy = lerp(tipY + 42, tipY, ek);
          op = clamp01(u / 0.25);
        } else if (scriptedK < 0.74) {
          const u = clamp01((scriptedK - 0.50) / 0.24);
          const dip = Math.sin(u * Math.PI);
          cy = tipY + dip * 1.6;
          sc = 1 - 0.14 * dip;
        } else {
          const u = clamp01((scriptedK - 0.74) / 0.26);
          const ek = 1 - Math.pow(1 - u, 3);
          cx = tipX + 14 * ek;
          cy = tipY + 18 * ek;
          op = 1 - ek;
        }
        const ck = `${cx.toFixed(1)}|${cy.toFixed(1)}|${op.toFixed(3)}|${sc.toFixed(3)}`;
        if (ck !== lastCursorKey) {
          lastCursorKey = ck;
          cursorEl.style.opacity = op.toFixed(3);
          cursorEl.style.transform = `translate3d(${cx.toFixed(1)}px, ${cy.toFixed(1)}px, 0) scale(${sc.toFixed(3)})`;
        }
      }
    }
  }
  resize();
  function refresh() { shownStep = -1; shownSlab = ''; request(); }
  return { set, render, resize, setRecording, refresh, setScriptedClick, resetUserOverride, canvas };
}

// ---- Scroll-driven section ----
// <section data-unet-scroll> holds a sticky .unet-stage with a [data-unet] view. #model rises over
// #integrate as the live view of the generate.py run, pins for 400vh to explode the 18 slabs
// (0 to 38% of the pin) and step through the 51 evaluations (28% to 92%, holding the completed
// image through 100%), and then hands off to #notebook. Nothing moves while the page is still.
// The recording starts loading right after the document has parsed; until it arrives the slabs stay plain.
const DATA_URL = 'assets/diffusion/';
// Settles when the recording has loaded or failed, so the page's other demos can hold their larger files back
// until this one has what it needs.
let settleUnet;
window.caliperUnetSettled = new Promise((resolve) => { settleUnet = resolve; });
function mountScroll(section) {
  const viewEl = section.querySelector('[data-unet]');
  const stage = section.querySelector('.unet-stage');
  const panel = section.querySelector('.unet-panel');
  const head = section.querySelector('[data-unet-head]');
  if (!viewEl || !stage || !panel) { settleUnet(); return; }
  let view;
  let raf = 0, visible = true, lastView = '', lastHandoff = '';
  let snapNext = true, smoothP = 0, lastNow = 0;
  const easeOut = (u) => 1 - Math.pow(1 - u, 3);
  function makeGate(durSec) {
    return { active: null, val: 0, from: 0, to: 0, elapsed: 0, dur: durSec, moving: false };
  }
  function setGate(g, next, instant) {
    const b = Boolean(next);
    const target = b ? 1 : 0;
    if (instant) {
      g.active = b;
      g.val = g.from = g.to = target;
      g.elapsed = g.dur;
      g.moving = false;
      return;
    }
    if (g.active === b && g.to === target) return;
    g.active = b;
    g.from = g.val;
    g.to = target;
    g.elapsed = 0;
    g.moving = true;
  }
  function advanceGate(g, dt) {
    if (!g.moving) return false;
    g.elapsed += dt;
    const u = g.dur > 0 ? Math.min(1, g.elapsed / g.dur) : 1;
    g.val = g.from + (g.to - g.from) * easeOut(u);
    if (u >= 1) { g.val = g.to; g.moving = false; }
    return g.moving;
  }
  const inGate = makeGate(0.44);
  const headGate = makeGate(0.28);
  const explodeGate = makeGate(0.58);
  const clickGate = makeGate(0.62);
  const exitDimGate = makeGate(0.42);
  const exitFadeGate = makeGate(0.28);
  const allGates = [inGate, headGate, explodeGate, clickGate, exitDimGate, exitFadeGate];
  const SCRIPTED_SLAB = 'down1';
  const JUMP = 0.22;

  const request = () => { if (!raf && visible) { lastNow = 0; raf = requestAnimationFrame(unetFrame); } };
  const force = () => { lastView = ''; lastHandoff = ''; request(); };
  const snap = () => { lastView = ''; lastHandoff = ''; snapNext = true; request(); };
  try { view = createUnetView(viewEl, { look: 'panel', labels: true, onRequest: force }); } catch (e) { section.classList.add('is-static'); settleUnet(); return; }
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
  let frames = 1;

  function progress() {
    const top = parseFloat(getComputedStyle(stage).top) || 0;
    const r = section.getBoundingClientRect();
    const stageH = stage.offsetHeight;
    const range = Math.max(1, section.offsetHeight - 2 * stageH);
    const approach = clamp01((window.innerHeight - r.top) / Math.max(1, window.innerHeight - top));
    const pinned = clamp01((top - r.top) / range);
    const exit = clamp01((top - r.top - range) / Math.max(1, stageH));
    return { approach, pinned, exit };
  }
  function unetFrame(now) {
    raf = 0;
    const ts = typeof now === 'number' ? now : performance.now();
    const dt = lastNow ? Math.min(0.05, Math.max(0, (ts - lastNow) / 1000)) : 1 / 60;
    lastNow = ts;

    let t, az, el, lift, step;
    let labelAlpha = 1;
    let keepGoing = false;
    if (reduced.matches) {
      snapNext = false;
      for (const g of allGates) setGate(g, g === inGate || g === headGate || g === explodeGate || g === clickGate, true);
      view.setScriptedClick(SCRIPTED_SLAB, 1, { isReduced: true, active: true });
      smoothP = 1;
      t = 1; az = -30; el = 26; lift = 0; labelAlpha = 1; step = frames - 1;
      if (lastHandoff !== 'R') {
        lastHandoff = 'R';
        panel.style.opacity = '';
        panel.style.filter = '';
        panel.style.transform = '';
        panel.style.pointerEvents = '';
        if (head) head.style.opacity = '';
      }
    } else {
      const { approach: q, pinned: p, exit: x } = progress();
      if (p <= 0.001 && q < 0.05) view.resetUserOverride();
      const jumped = snapNext || Math.abs(p - smoothP) > JUMP;
      if (jumped) {
        snapNext = false;
        smoothP = p;
      } else {
        const alpha = 1 - Math.exp(-dt / 0.09);
        smoothP += (p - smoothP) * alpha;
        if (Math.abs(p - smoothP) < 0.0004) smoothP = p;
        else keepGoing = true;
      }

      setGate(inGate, q >= 0.16 || p > 0, jumped);
      setGate(headGate, q >= 0.85 || p > 0, jumped);
      setGate(explodeGate, p >= 0.06, jumped);
      setGate(clickGate, p >= 0.22, jumped);
      setGate(exitDimGate, x >= 0.18, jumped);
      setGate(exitFadeGate, x >= 0.80, jumped);

      for (const g of allGates) {
        if (advanceGate(g, dt)) keepGoing = true;
      }
      view.setScriptedClick(SCRIPTED_SLAB, clickGate.val, { isReduced: false, active: clickGate.target === 1 });

      // Discrete explode pops the 18 slabs open crisply; continuous scroll scrubs the 51 evaluations and orbit.
      t = explodeGate.val;
      step = Math.min(frames - 1, Math.floor(clamp01((smoothP - 0.14) / 0.78) * frames));
      const k = ease(smoothP);
      az = lerp(-8, -12, inGate.val) + lerp(0, -18, k);
      el = lerp(36, 32, inGate.val) + lerp(0, -6, k);
      lift = 0;
      labelAlpha = inGate.val;

      const handoffKey = `${inGate.val.toFixed(4)}|${headGate.val.toFixed(4)}|${exitDimGate.val.toFixed(4)}|${exitFadeGate.val.toFixed(4)}`;
      if (handoffKey !== lastHandoff) {
        lastHandoff = handoffKey;
        const inOp = inGate.val;
        const outOp = 1 - exitFadeGate.val;
        const op = Math.min(inOp, outOp);
        const sc = 0.965 + 0.035 * inGate.val - 0.035 * exitDimGate.val;
        panel.style.opacity = op < 0.9995 ? op.toFixed(4) : '';
        panel.style.filter = exitDimGate.val > 0.0005 ? `brightness(${(1 - 0.52 * exitDimGate.val).toFixed(3)})` : '';
        panel.style.transform = Math.abs(sc - 1) > 0.0005 ? `scale(${sc.toFixed(4)})` : '';
        panel.style.pointerEvents = (inOp < 0.15 || exitDimGate.val > 0.5) ? 'none' : '';
        if (head) {
          const hOp = Math.min(headGate.val, 1 - exitFadeGate.val);
          head.style.opacity = hOp <= 0.0005 ? '0' : hOp >= 0.9995 ? '1' : hOp.toFixed(4);
        }
      }
    }
    const viewKey = `${t.toFixed(4)}|${step}|${az.toFixed(3)}|${el.toFixed(3)}|${lift.toFixed(4)}|${labelAlpha.toFixed(3)}|${clickGate.val.toFixed(4)}|${viewEl.clientWidth}x${viewEl.clientHeight}`;
    if (viewKey !== lastView) {
      lastView = viewKey;
      view.set({ t, az, el, lift, labelAlpha, step });
      view.render();
    }
    if (keepGoing && visible && !reduced.matches) {
      raf = requestAnimationFrame(unetFrame);
    }
  }
  window.addEventListener('scroll', request, { passive: true });
  let loading = false, tries = 0, loadingTimer = 0;
  // The recording starts loading on the first idle moment after the document has parsed, so it is ready
  // before the visitor reaches the section. The loads that follow the first paint wait for that idle moment,
  // and the section being near the viewport does not matter.
  function load() {
    if (loading) return;
    loading = true;
    tries += 1;
    section.dataset.unetData = 'loading';
    // A quiet note appears only when the visitor is already at the view and the data is still on its way.
    clearTimeout(loadingTimer);
    loadingTimer = setTimeout(() => { if (section.dataset.unetData === 'loading' && visible) showNote('Loading the recorded tensors.'); }, 700);
    const idle = window.requestIdleCallback || ((f) => setTimeout(f, 1));
    idle(async () => {
      try {
        const { loadRecording, VIRIDIS_RGBA } = await import('./unet-data.js?v=202612021500');
        const rec = await loadRecording(new URL(DATA_URL, document.baseURI), { early: true });
        frames = rec.frameCount;
        view.setRecording(rec, VIRIDIS_RGBA);
        section.dataset.unetData = 'ready';
        rec.x0Ready.then(() => { view.refresh(); force(); }, () => {}).then(settleUnet);
        clearTimeout(loadingTimer);
        showNote('');
        force();
      } catch (e) {
        section.dataset.unetData = 'error';
        section.dataset.unetError = String((e && e.message) || e);
        console.error('Caliper: the recorded U-Net tensors did not load.', e);
        if (tries < 2) {
          loading = false;
          setTimeout(load, 2000);
        } else {
          showNote(`The recorded tensors did not load (${section.dataset.unetError}). Reload the page to try again.`);
          settleUnet();
        }
      }
    }, { timeout: 1000 });
  }
  // A failed load says so inside the view, so the empty slabs never stand as the result.
  let note = null;
  function showNote(text) {
    if (!text) { if (note) note.hidden = true; return; }
    if (!note) {
      note = document.createElement('p');
      note.className = 'unet-note';
      note.setAttribute('role', 'status');
      Object.assign(note.style, {
        position: 'absolute', left: '12px', right: '12px', bottom: '12px', margin: '0', padding: '8px 10px',
        background: 'rgba(18, 17, 15, .92)', border: '1px solid #4b4945', color: '#c1baaa', font: '12px/1.4 var(--text)',
      });
      viewEl.append(note);
    }
    note.textContent = text;
    note.hidden = false;
  }
  const start = () => setTimeout(load, 0);
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start, { once: true }); else start();
  new IntersectionObserver((entries) => {
    const now = entries.some((e) => e.isIntersecting);
    if (now !== visible) {
      visible = now;
      if (visible) request(); else unetFrame();
    }
  }, { rootMargin: '50% 0px' }).observe(section);
  new ResizeObserver(() => { view.resize(); force(); }).observe(viewEl);
  window.addEventListener('resize', () => { view.resize(); force(); }, { passive: true });
  reduced.addEventListener('change', snap);
  document.fonts.ready.then(() => { view.resize(); force(); });
  snap();
}
document.querySelectorAll('[data-unet-scroll]').forEach(mountScroll);
