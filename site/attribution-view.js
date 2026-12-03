// Word Attribution 3D Word Layer Stack view: one Three.js WebGL context showing the predicted image
// on an architectural plinth with seven translucent bicubic DAAM jet heatmap layers stacked above it,
// screen-space ribbon edges, vertical projection guides, edge labels with SVG leaders, and an optional
// 2D-canvas + native-DOM mirror for Caliper JS. Renders strictly on demand; no internal rAF loop.
import * as THREE from 'three';
import { fetchBlobWithProgress, createResourceTracker } from './loading-gate.js?v=202612031600';

const WORDS = 7;
const MAP = 64;
const CELLS = MAP * MAP;
const EVALS = 51;
const TILE = 512;
const COLS = 8;
const ROWS = 7;

const S = 2.6;
const HS = S * 0.5;
const PLINTH_H = 0.036;
const BASE_Y = 0.001;
const FOV = 24;
const LABEL_GAP = 15;
const CORNERS = [[-HS, -HS], [HS, -HS], [HS, HS], [-HS, HS]];
const WORLD_UP = new THREE.Vector3(0, 1, 0);

const rgb = (hex) => [((hex >> 16) & 255) / 255, ((hex >> 8) & 255) / 255, (hex & 255) / 255];

const COL_FILL_TOP = rgb(0x181715);
const COL_FILL_SIDE = rgb(0x12110f);
const COL_EDGE = rgb(0x3d3c39);
const COL_LAYER_EDGE = rgb(0x56534d);
const COL_BASE_FRAME = rgb(0x7a756b);
const COL_BRONZE = rgb(0xb38b59);

// Orientation gizmo colours, the same as the U-Net view's (unet.js GZ).
const GZ = { disc: '#1e1d19', ring: '#393834',
  x: { ball: '#67434e', letter: '#2d121b', line: '#885a67', neg: '#7b666b' },
  y: { ball: '#5aa69f', letter: '#002922', line: '#7baaa4', neg: '#4e5857' },
  z: { ball: '#5f78a2', letter: '#00143d', line: '#586f8f', neg: '#464d53' } };
const GZ_AXES = [['X', new THREE.Vector3(1, 0, 0), GZ.x], ['Y', new THREE.Vector3(0, 1, 0), GZ.y], ['Z', new THREE.Vector3(0, 0, 1), GZ.z]];

const LEADER_DEFAULT = '#3a3834';
const LEADER_SELECTED = '#b38b59';
const LEADER_DIM = 'rgba(58,56,52,0.38)';

const STYLE = `
.at-canvas, .at-mirror-canvas { position: absolute; inset: 0; width: 100%; height: 100%; display: block; pointer-events: none; }
.at-gizmo { position: absolute; top: 14px; right: 18px; width: 112px; height: 112px; pointer-events: none; z-index: 2; }
.at-leaders { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; overflow: visible; }
.at-labels { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; overflow: hidden; }
.at-wlabel { position: absolute; left: 0; top: 0; white-space: nowrap; font: 12px/1 "Plex Condensed", -apple-system, "Helvetica Neue", sans-serif; letter-spacing: .02em; color: #c8c4bc; }
.at-wlabel.is-selected { color: #b38b59; }
.at-wlabel.is-dim { color: rgba(165, 164, 162, 0.36); }
.at-stage3d.is-interactive { cursor: grab; touch-action: pan-y; -webkit-user-select: none; user-select: none; }
.at-stage3d.is-interactive[data-hover]:not([data-hover=""]) { cursor: pointer; }
.at-stage3d.is-interactive.is-dragging { cursor: grabbing; }
.at-readout { position: absolute; left: 10px; top: 10px; width: 218px; padding: 7px 9px 9px; background: #181715; border: 1px solid #393836; font: 12px/1.35 "Plex Condensed", -apple-system, "Helvetica Neue", sans-serif; color: #ccc9c4; pointer-events: none; white-space: nowrap; z-index: 2; }
.at-readout[hidden] { display: none; }
.at-readout .ro-title { color: #d5d4d0; }
.at-readout .ro-meta { color: #83827e; }
.at-readout .ro-bar { display: block; width: 100%; height: 6px; margin-top: 6px; image-rendering: auto; background: #12110f; }
.at-readout .ro-scale { display: flex; justify-content: space-between; gap: 12px; color: #83827e; }
.at-readout div:empty { display: none; }
@media (max-width: 600px) {
  .at-gizmo { top: 10px; right: 10px; width: 84px; height: 84px; }
  .at-readout { left: 8px; top: 8px; width: 188px; padding: 5px 7px 7px; font-size: 11px; }
}
`;

const OVER = {
  transparent: true,
  depthTest: false,
  depthWrite: false,
  blending: THREE.CustomBlending,
  blendEquation: THREE.AddEquation,
  blendSrc: THREE.OneFactor,
  blendDst: THREE.OneMinusSrcAlphaFactor,
  blendSrcAlpha: THREE.OneFactor,
  blendDstAlpha: THREE.OneMinusSrcAlphaFactor,
};

const clamp01 = (x) => (x < 0 ? 0 : x > 1 ? 1 : x);
const lerp = (a, b, k) => a + (b - a) * k;
const q = (v) => Math.round(v * 1e4) / 1e4;
const fmt = (v) => (Math.abs(v) >= 100 ? v.toFixed(1) : Math.abs(v) >= 10 ? v.toFixed(2) : v.toFixed(3));

function jetRgb(x) {
  const t = clamp01(x);
  const r = clamp01(Math.min((t - 0.35) / 0.31, 1.0 - 0.5 * Math.max(0.0, (t - 0.89) / 0.11)));
  const g = clamp01(Math.min((t - 0.125) / 0.25, (0.91 - t) / 0.27));
  const b = clamp01(Math.min(0.5 + 0.5 * (t / 0.11), (0.65 - t) / 0.31));
  return [Math.round(r * 255), Math.round(g * 255), Math.round(b * 255)];
}

// ---- Loading ----

async function decodeUrl(url, label) {
  const img = new Image();
  img.decoding = 'async';
  img.src = url;
  if (typeof img.decode === 'function') {
    await img.decode();
  } else {
    await new Promise((resolve, reject) => {
      img.onload = () => resolve();
      img.onerror = () => reject(new Error(`${label}: decode failed`));
    });
  }
  return img;
}

async function decodeFrames(blob, objUrl) {
  if (typeof createImageBitmap === 'function') {
    try {
      const [bmp] = await Promise.all([
        createImageBitmap(blob, {
          colorSpaceConversion: 'none',
          premultiplyAlpha: 'none',
          imageOrientation: 'none',
        }),
        // Also pre-decode the object URL so CSS background-image paints without a second download or flash.
        decodeUrl(objUrl, 'frames.jpg').catch(() => {}),
      ]);
      return bmp;
    } catch {
      // Fall back to HTMLImageElement if createImageBitmap options are unsupported.
    }
  }
  return decodeUrl(objUrl, 'frames.jpg');
}

export async function loadAttribution(baseUrl, { onProgress = null } = {}) {
  const base = new URL(baseUrl, typeof document === 'undefined' ? undefined : document.baseURI);
  const tracker = createResourceTracker(3, onProgress);

  const bundleTask = fetchBlobWithProgress(
    new URL('bundle.json?v=202611300610', base),
    'bundle.json',
    (f) => tracker.setFraction('bundle', f * 0.9),
  ).then((b) => b.text()).then((t) => {
    const parsed = JSON.parse(t);
    tracker.complete('bundle');
    return parsed;
  });

  const mapsTask = fetchBlobWithProgress(
    new URL('maps.bin?v=202611300610', base),
    'maps.bin',
    (f) => tracker.setFraction('maps', f * 0.9),
  ).then((b) => b.arrayBuffer()).then((buf) => {
    const expectedBytes = EVALS * WORDS * CELLS;
    if (buf.byteLength !== expectedBytes) {
      throw new Error(`maps.bin: ${buf.byteLength} bytes, expected ${expectedBytes}`);
    }
    tracker.complete('maps');
    return buf;
  });

  const framesTask = fetchBlobWithProgress(
    new URL('frames.jpg?v=202611300610', base),
    'frames.jpg',
    (f) => tracker.setFraction('frames', f * 0.85),
  ).then(async (frameBlob) => {
    const framesUrl = URL.createObjectURL(frameBlob);
    try {
      const frames = await decodeFrames(frameBlob, framesUrl);
      const fw = frames.naturalWidth || frames.width;
      const fh = frames.naturalHeight || frames.height;
      if (fw !== COLS * TILE || fh !== ROWS * TILE) {
        if (typeof frames.close === 'function') frames.close();
        throw new Error(`frames.jpg: decoded ${fw}x${fh}`);
      }
      tracker.complete('frames');
      return { frames, framesUrl };
    } catch (err) {
      URL.revokeObjectURL(framesUrl);
      throw err;
    }
  });

  const [bundle, mapBuf, { frames, framesUrl }] = await Promise.all([bundleTask, mapsTask, framesTask]);
  const shape = bundle.maps && bundle.maps.shape;
  const fr = bundle.frames;
  if (!Array.isArray(bundle.words) || bundle.words.length !== WORDS
    || !Array.isArray(bundle.evaluations) || bundle.evaluations.length !== EVALS
    || !shape || shape.join() !== [EVALS, WORDS, MAP, MAP].join()
    || !fr || fr.tile !== TILE || fr.columns !== COLS || fr.rows !== ROWS || fr.count !== EVALS) {
    URL.revokeObjectURL(framesUrl);
    if (typeof frames.close === 'function') frames.close();
    throw new Error('bundle.json: unexpected shape');
  }
  return {
    bundle,
    words: bundle.words.map((w) => w.text),
    count: EVALS,
    maps: new Uint8Array(mapBuf),
    frames,
    framesUrl,
  };
}

// ---- Shaders (GLSL3, premultiplied sRGB output matching unet.js) ----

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
  vec2 sa = ca.xy / ca.w * 0.5 * uRes;
  vec2 sb = cb.xy / cb.w * 0.5 * uRes;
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
precision highp float;
in vec4 vCol;
in float vSide;
in float vHalf;
layout(location = 0) out highp vec4 fragColor;
void main() {
  float a = vCol.a * clamp(vHalf + 0.5 - abs(vSide), 0.0, 1.0);
  fragColor = vec4(vCol.rgb * a, a);
}`;

const FILL_VERT = /* glsl */`
out float vTop;
void main() {
  vTop = step(0.5, normal.y);
  gl_Position = projectionMatrix * viewMatrix * modelMatrix * vec4(position, 1.0);
}`;

const FILL_FRAG = /* glsl */`
precision highp float;
in float vTop;
uniform vec3 uTop, uSide;
uniform float uA;
layout(location = 0) out highp vec4 fragColor;
void main() {
  fragColor = vec4(mix(uSide, uTop, vTop) * uA, uA);
}`;

const PLANE_VERT = /* glsl */`
out vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = projectionMatrix * viewMatrix * modelMatrix * vec4(position, 1.0);
}`;

// Shared bicubic sampler (Keys a = -0.75, matching PyTorch align_corners=False) and Matplotlib jet.
const HEAT_COMMON = /* glsl */`
float cubicInner(float d) {
  return (1.25 * d - 2.25) * d * d + 1.0;
}
float cubicOuter(float d) {
  return ((-0.75 * d + 3.75) * d - 6.0) * d + 3.0;
}
vec4 cubicWeights(float f) {
  return vec4(
    cubicOuter(1.0 + f),
    cubicInner(f),
    cubicInner(1.0 - f),
    cubicOuter(2.0 - f)
  );
}
float sampleHeat(int word, vec2 uv) {
  vec2 g = uv * 64.0 - 0.5;
  ivec2 b = ivec2(floor(g));
  vec2 f = g - vec2(b);
  vec4 wx = cubicWeights(f.x);
  vec4 wy = cubicWeights(f.y);
  int yOff = word * 64;
  float sum = 0.0;
  for (int j = 0; j < 4; j++) {
    int py = clamp(b.y + j - 1, 0, 63) + yOff;
    float row = 0.0;
    for (int i = 0; i < 4; i++) {
      int px = clamp(b.x + i - 1, 0, 63);
      row += wx[i] * texelFetch(uHeat, ivec2(px, py), 0).r;
    }
    sum += wy[j] * row;
  }
  return clamp(sum, 0.0, 1.0);
}
vec3 jet(float x) {
  float t = clamp(x, 0.0, 1.0);
  float r = clamp(min((t - 0.35) / 0.31, 1.0 - 0.5 * max(0.0, (t - 0.89) / 0.11)), 0.0, 1.0);
  float g = clamp(min((t - 0.125) / 0.25, (0.91 - t) / 0.27), 0.0, 1.0);
  float b = clamp(min(0.5 + 0.5 * (t / 0.11), (0.65 - t) / 0.31), 0.0, 1.0);
  return vec3(r, g, b);
}`;

const BASE_FRAG = /* glsl */`
precision highp float;
in vec2 vUv;
uniform sampler2D uFrame;
uniform sampler2D uHeat;
uniform vec2 uTile;
uniform float uFocus;
uniform float uAlpha;
uniform float uWeights[7];
layout(location = 0) out highp vec4 fragColor;
${HEAT_COMMON}
void main() {
  vec2 imgUv = vec2(vUv.x, 1.0 - vUv.y);
  vec2 frameUv = (uTile + clamp(imgUv, vec2(0.5 / 512.0), vec2(511.5 / 512.0))) / vec2(8.0, 7.0);
  vec3 baseRgb = texture(uFrame, frameUv).rgb;
  if (uFocus > 0.001) {
    vec3 overRgb = vec3(0.0);
    float wSum = 0.0;
    for (int i = 0; i < 7; i++) {
      float w = uWeights[i];
      if (w > 0.001) {
        overRgb += w * jet(sampleHeat(i, imgUv));
        wSum += w;
      }
    }
    if (wSum > 0.001) {
      overRgb /= wSum;
      baseRgb = mix(baseRgb, overRgb, 0.50 * uFocus * clamp(wSum, 0.0, 1.0));
    }
  }
  fragColor = vec4(baseRgb * uAlpha, uAlpha);
}`;

const LAYER_FRAG = /* glsl */`
precision highp float;
in vec2 vUv;
uniform sampler2D uHeat;
uniform int uWord;
uniform float uFocus;
uniform float uSel;
uniform float uAlpha;
layout(location = 0) out highp vec4 fragColor;
${HEAT_COMMON}
void main() {
  vec2 imgUv = vec2(vUv.x, 1.0 - vUv.y);
  float h = sampleHeat(uWord, imgUv);
  vec3 heatCol = jet(h);
  float aStack = smoothstep(0.13, 0.36, h) * mix(0.28, 0.62, smoothstep(0.32, 0.85, h));
  float aSel = smoothstep(0.06, 0.22, h) * mix(0.44, 0.88, smoothstep(0.18, 0.72, h));
  float heatA = mix(aStack, aSel, uSel) * mix(1.0, mix(0.08, 1.0, uSel), uFocus);
  float glassA = 0.025 * mix(1.0, mix(0.3, 1.0, uSel), uFocus);
  vec3 glassCol = vec3(0.09411765, 0.09019608, 0.08235294);
  vec3 premul = glassCol * glassA * (1.0 - heatA) + heatCol * heatA;
  float outA = (glassA * (1.0 - heatA) + heatA) * uAlpha;
  fragColor = vec4(premul * uAlpha, outA);
}`;

// ---- DOM Label Layer Helper ----

function createLabelOverlay(container, words) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('class', 'at-leaders');
  svg.setAttribute('aria-hidden', 'true');

  const labelsEl = document.createElement('div');
  labelsEl.className = 'at-labels';
  labelsEl.setAttribute('aria-hidden', 'true');

  const items = [];
  for (let w = 0; w < WORDS; w++) {
    const el = document.createElement('div');
    el.className = 'at-wlabel';
    el.textContent = words[w];
    labelsEl.append(el);

    const line = document.createElementNS('http://www.w3.org/2000/svg', 'polyline');
    line.setAttribute('fill', 'none');
    line.setAttribute('stroke', LEADER_DEFAULT);
    line.setAttribute('stroke-width', '1');
    svg.append(line);

    items.push({ w, el, line, width: 0, lx: 0, ly: 0, ax: 0, ay: 0, colX: 0, placed: false });
  }
  container.append(svg, labelsEl);
  return { svg, labelsEl, items };
}

// ---- View ----

export function createAttributionView(host, data, { interactive = true, onRequest = null, onSelect = null } = {}) {
  if (!document.getElementById('attrib-view-style')) {
    const style = document.createElement('style');
    style.id = 'attrib-view-style';
    style.textContent = STYLE;
    document.head.append(style);
  }

  const words = data.words.map((w) => (typeof w === 'string' ? w : w.text));

  const canvas = document.createElement('canvas');
  canvas.className = 'at-canvas';
  canvas.setAttribute('aria-hidden', 'true');
  host.append(canvas);

  const primaryOverlay = createLabelOverlay(host, words);

  // Readout card for hovered or pinned word layer, matching unet.js styling.
  const roBox = document.createElement('div');
  roBox.className = 'at-readout';
  roBox.hidden = true;
  roBox.innerHTML = '<div class="ro-title"></div><div class="ro-meta"></div><canvas class="ro-bar" width="256" height="1"></canvas><div class="ro-scale"><span></span><span></span></div><div class="ro-meta ro-hint"></div>';
  host.append(roBox);

  // Orientation gizmo in the top-right corner, drawn like the U-Net view's and the app's.
  const gizmo = document.createElement('canvas');
  gizmo.className = 'at-gizmo';
  gizmo.setAttribute('aria-hidden', 'true');
  host.append(gizmo);
  const roTitle = roBox.querySelector('.ro-title');
  const roMeta = roBox.querySelector('.ro-meta');
  const roBar = roBox.querySelector('.ro-bar');
  const [roScaleMin, roScaleMax] = roBox.querySelectorAll('.ro-scale span');
  const roHint = roBox.querySelector('.ro-hint');
  {
    const ctx = roBar.getContext('2d');
    if (ctx) {
      const img = ctx.createImageData(256, 1);
      for (let i = 0; i < 256; i++) {
        const [r, g, b] = jetRgb(i / 255);
        const o = i * 4;
        img.data[o] = r;
        img.data[o + 1] = g;
        img.data[o + 2] = b;
        img.data[o + 3] = 255;
      }
      ctx.putImageData(img, 0, 0);
    }
  }

  let DPR = Math.min(window.devicePixelRatio || 1, 2);
  const renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true,
    alpha: true,
    premultipliedAlpha: true,
    powerPreference: 'low-power',
  });
  renderer.setPixelRatio(DPR);
  renderer.setClearColor(0x000000, 0);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(FOV, 1, 0.1, 200);
  const lineUniforms = {
    uRes: { value: new THREE.Vector2(1, 1) },
    uDpr: { value: DPR },
  };

  // Local 2-triangle ribbon quad for instanced screen-space lines.
  const segGeo = new THREE.BufferGeometry();
  segGeo.setAttribute('position', new THREE.BufferAttribute(
    new Float32Array([0, -1, 0, 1, -1, 0, 1, 1, 0, 0, 1, 0]), 3,
  ));
  segGeo.setIndex([0, 1, 2, 0, 2, 3]);

  function lineBatch(cap) {
    const g = new THREE.InstancedBufferGeometry();
    g.index = segGeo.index;
    g.setAttribute('position', segGeo.getAttribute('position'));
    const A = new Float32Array(cap * 3);
    const B = new Float32Array(cap * 3);
    const C = new Float32Array(cap * 4);
    const Wd = new Float32Array(cap);
    const aA = new THREE.InstancedBufferAttribute(A, 3).setUsage(THREE.DynamicDrawUsage);
    const aB = new THREE.InstancedBufferAttribute(B, 3).setUsage(THREE.DynamicDrawUsage);
    const aC = new THREE.InstancedBufferAttribute(C, 4).setUsage(THREE.DynamicDrawUsage);
    const aW = new THREE.InstancedBufferAttribute(Wd, 1).setUsage(THREE.DynamicDrawUsage);
    g.setAttribute('iA', aA);
    g.setAttribute('iB', aB);
    g.setAttribute('iCol', aC);
    g.setAttribute('iW', aW);
    g.instanceCount = 0;

    const mat = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      uniforms: lineUniforms,
      vertexShader: LINE_VERT,
      fragmentShader: LINE_FRAG,
      ...OVER,
    });
    const mesh = new THREE.Mesh(g, mat);
    mesh.frustumCulled = false;

    let n = 0;
    return {
      mesh,
      reset() { n = 0; },
      add(ax, ay, az, bx, by, bz, r, gCol, bCol, alpha, w) {
        if (n >= cap) return;
        const i3 = n * 3;
        const i4 = n * 4;
        A[i3] = ax; A[i3 + 1] = ay; A[i3 + 2] = az;
        B[i3] = bx; B[i3 + 1] = by; B[i3 + 2] = bz;
        C[i4] = r; C[i4 + 1] = gCol; C[i4 + 2] = bCol; C[i4 + 3] = alpha;
        Wd[n] = w;
        n++;
      },
      commit() {
        g.instanceCount = n;
        mesh.visible = n > 0;
        if (n > 0) {
          aA.needsUpdate = true;
          aB.needsUpdate = true;
          aC.needsUpdate = true;
          aW.needsUpdate = true;
        }
      },
      dispose() {
        g.dispose();
        mat.dispose();
      },
    };
  }

  // ---- Textures ----
  const atlas = new THREE.Texture(data.frames);
  atlas.colorSpace = THREE.NoColorSpace;
  atlas.minFilter = THREE.LinearFilter;
  atlas.magFilter = THREE.LinearFilter;
  atlas.generateMipmaps = false;
  atlas.flipY = false;
  atlas.premultiplyAlpha = false;
  atlas.needsUpdate = true;

  const heatData = new Uint8Array(WORDS * CELLS);
  const heat = new THREE.DataTexture(heatData, MAP, MAP * WORDS, THREE.RedFormat, THREE.UnsignedByteType);
  heat.colorSpace = THREE.NoColorSpace;
  heat.minFilter = THREE.NearestFilter;
  heat.magFilter = THREE.NearestFilter;
  heat.generateMipmaps = false;
  heat.flipY = false;
  heat.unpackAlignment = 1;
  heat.needsUpdate = true;

  // ---- Base Plinth, Image Plane, Frame Edges, and Projection Drop Guides ----
  const plinthGeo = new THREE.BoxGeometry(S, PLINTH_H, S);
  const plinthUniforms = {
    uTop: { value: new THREE.Vector3(...COL_FILL_TOP) },
    uSide: { value: new THREE.Vector3(...COL_FILL_SIDE) },
    uA: { value: 1 },
  };
  const plinthMat = new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    uniforms: plinthUniforms,
    vertexShader: FILL_VERT,
    fragmentShader: FILL_FRAG,
    side: THREE.FrontSide,
    ...OVER,
  });
  const plinth = new THREE.Mesh(plinthGeo, plinthMat);
  plinth.position.y = -PLINTH_H * 0.5;
  plinth.frustumCulled = false;
  plinth.renderOrder = 0;
  scene.add(plinth);

  const planeGeo = new THREE.PlaneGeometry(S, S).rotateX(-Math.PI / 2);

  const baseWeights = new Float32Array(WORDS);
  const baseUniforms = {
    uFrame: { value: atlas },
    uHeat: { value: heat },
    uTile: { value: new THREE.Vector2(0, 0) },
    uFocus: { value: 0 },
    uAlpha: { value: 1 },
    uWeights: { value: baseWeights },
  };
  const baseMat = new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    uniforms: baseUniforms,
    vertexShader: PLANE_VERT,
    fragmentShader: BASE_FRAG,
    ...OVER,
  });
  const baseMesh = new THREE.Mesh(planeGeo, baseMat);
  baseMesh.position.y = BASE_Y;
  baseMesh.frustumCulled = false;
  baseMesh.renderOrder = 1;
  scene.add(baseMesh);

  const baseLines = lineBatch(12);
  baseLines.mesh.renderOrder = 2;
  scene.add(baseLines.mesh);

  const dropLines = lineBatch(WORDS * 4);
  dropLines.mesh.renderOrder = 4;
  scene.add(dropLines.mesh);

  // ---- Seven Word Layers (w = 0 'a' at top, w = 6 'light' closest to base) ----
  const layers = [];
  for (let w = 0; w < WORDS; w++) {
    const slot = WORDS - 1 - w;
    const group = new THREE.Group();
    const uniforms = {
      uHeat: { value: heat },
      uWord: { value: w },
      uFocus: { value: 0 },
      uSel: { value: 0 },
      uAlpha: { value: 1 },
    };
    const mat = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      uniforms,
      vertexShader: PLANE_VERT,
      fragmentShader: LAYER_FRAG,
      ...OVER,
    });
    const mesh = new THREE.Mesh(planeGeo, mat);
    mesh.frustumCulled = false;
    mesh.renderOrder = 10 + slot * 2;

    const lines = lineBatch(4);
    lines.mesh.renderOrder = 10 + slot * 2 + 1;

    group.add(mesh, lines.mesh);
    scene.add(group);
    layers.push({ w, slot, group, mesh, uniforms, mat, lines });
  }
  const layerMeshes = layers.map((l) => l.mesh);

  // Bronze highlight outline for hovered and pinned word layers, matching unet.js.
  const highlight = lineBatch(8);
  highlight.mesh.renderOrder = 1001;
  scene.add(highlight.mesh);

  // Fixed full-stack camera envelope: x,z in [-1.3, 1.3], y in [-0.04, 2.58].
  const envPts = [];
  for (const sx of [-1, 1]) {
    for (const sy of [-0.04, 2.58]) {
      for (const sz of [-1, 1]) {
        envPts.push(new THREE.Vector3(sx * HS, sy, sz * HS));
      }
    }
  }

  // Scratch vectors to avoid per-render allocations.
  const vBack = new THREE.Vector3();
  const vForward = new THREE.Vector3();
  const vRight = new THREE.Vector3();
  const vUp = new THREE.Vector3();
  const vTarget = new THREE.Vector3();
  const vProj = new THREE.Vector3();
  const layerY = new Float32Array(WORDS);
  const hostAnchors = Array.from({ length: WORDS }, () => ({ x: 0, y: 0 }));
  const mirrorAnchors = Array.from({ length: WORDS }, () => ({ x: 0, y: 0 }));
  const orderScratch = new Array(WORDS);

  // ---- State ----
  const state = {
    evaluation: 51,
    reveal: 1,
    assemble: 1,
    az: -24,
    el: 29,
    focus: 0,
    weights: new Float32Array(WORDS),
  };

  let W = 0;
  let H = 0;
  let lastKey = '';
  let shownEval = 0;
  let shownReadout = '';
  let hasRendered = false;
  let localRaf = 0;
  let lost = false;
  let disposed = false;
  let mirror = null;

  // ---- Interaction state ----
  let hover = -1;
  let pinned = -1;
  let dragAz = 0;
  let dragEl = 0;
  let mouse = null;
  let dragging = false;

  const ray = new THREE.Raycaster();
  const ndc = new THREE.Vector2();

  const request = () => {
    lastKey = '';
    if (onRequest) {
      onRequest();
    } else if (!localRaf && !disposed) {
      localRaf = requestAnimationFrame(() => {
        localRaf = 0;
        render();
      });
    }
  };

  function layerAt(clientX, clientY) {
    if (!hasRendered || state.reveal < 0.5 || !W || !H) return -1;
    const r = host.getBoundingClientRect();
    if (!r.width || !r.height) return -1;
    if (clientX < r.left || clientX > r.right || clientY < r.top || clientY > r.bottom) return -1;
    ndc.set(((clientX - r.left) / r.width) * 2 - 1, -((clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(ndc, camera);
    const hit = ray.intersectObjects(layerMeshes, false)[0];
    if (hit) {
      const found = layers.find((l) => l.mesh === hit.object);
      return found ? found.w : -1;
    }
    const lx = ((clientX - r.left) / r.width) * W;
    const ly = ((clientY - r.top) / r.height) * H;
    let bestW = -1;
    let bestDist = Infinity;
    for (let i = 0; i < WORDS; i++) {
      const it = primaryOverlay.items[i];
      if (!it.placed || !it.width) continue;
      if (lx >= it.lx - 6 && lx <= it.lx + it.width + 6 && ly >= it.ly - 8 && ly <= it.ly + 8) {
        const d = Math.abs(ly - it.ly);
        if (d < bestDist) {
          bestDist = d;
          bestW = it.w;
        }
      }
    }
    return bestW;
  }

  function setHover(idx) {
    if (idx === hover) return;
    hover = idx;
    host.dataset.hover = idx >= 0 ? words[idx] : '';
    request();
  }

  function setPinned(idx) {
    const next = (typeof idx === 'number' && idx >= 0 && idx < WORDS) ? idx : -1;
    if (next === pinned) return;
    pinned = next;
    host.dataset.pinned = pinned >= 0 ? words[pinned] : '';
    lastKey = '';
  }

  let onPointerDown = null;
  let onPointerMove = null;
  let onPointerEnd = null;
  let onPointerLeave = null;
  let onKeyDown = null;

  if (interactive) {
    host.classList.add('is-interactive');
    let down = null;
    onPointerDown = (e) => {
      if (e.button !== 0 || state.reveal < 0.5) return;
      down = {
        x: e.clientX,
        y: e.clientY,
        az: dragAz,
        el: dragEl,
        moved: false,
        id: e.pointerId,
        touch: e.pointerType !== 'mouse',
      };
    };
    onPointerMove = (e) => {
      if (down && down.id === e.pointerId) {
        const dx = e.clientX - down.x;
        const dy = e.clientY - down.y;
        if (!down.moved && Math.hypot(dx, dy) > 5) {
          down.moved = true;
          dragging = true;
          host.classList.add('is-dragging');
          try { host.setPointerCapture(e.pointerId); } catch {}
          setHover(-1);
        }
        if (down.moved) {
          // Touch drags orbit horizontally only; vertical swipes scroll the page.
          dragAz = down.az - dx * 0.35;
          if (!down.touch) dragEl = Math.max(-24, Math.min(40, down.el + dy * 0.25));
          request();
        }
        return;
      }
      if (e.pointerType === 'mouse') {
        mouse = { x: e.clientX, y: e.clientY };
        setHover(layerAt(e.clientX, e.clientY));
      }
    };
    onPointerEnd = (e) => {
      if (!down || down.id !== e.pointerId) return;
      const click = !down.moved && e.type === 'pointerup';
      down = null;
      dragging = false;
      host.classList.remove('is-dragging');
      if (click && state.reveal >= 0.5) {
        const w = layerAt(e.clientX, e.clientY);
        const next = (w >= 0 && w !== pinned) ? w : -1;
        setPinned(next);
        if (onSelect) onSelect(next);
        else request();
      } else if (!click && e.type === 'pointerup' && e.pointerType === 'mouse') {
        const r = host.getBoundingClientRect();
        if (e.clientX >= r.left && e.clientX <= r.right && e.clientY >= r.top && e.clientY <= r.bottom) {
          mouse = { x: e.clientX, y: e.clientY };
          setHover(layerAt(e.clientX, e.clientY));
        } else {
          mouse = null;
          setHover(-1);
        }
      }
    };
    onPointerLeave = (e) => {
      if (e.pointerType === 'mouse') {
        mouse = null;
        if (!down) setHover(-1);
      }
    };
    onKeyDown = (e) => {
      if (e.key === 'Escape' && pinned >= 0) {
        setPinned(-1);
        if (onSelect) onSelect(-1);
        else request();
      }
    };
    host.addEventListener('pointerdown', onPointerDown);
    host.addEventListener('pointermove', onPointerMove);
    host.addEventListener('pointerup', onPointerEnd);
    host.addEventListener('pointercancel', onPointerEnd);
    host.addEventListener('pointerleave', onPointerLeave);
    document.addEventListener('keydown', onKeyDown);
  }

  function set(partial) {
    if (!partial || disposed) return;
    if (partial.evaluation !== undefined) state.evaluation = partial.evaluation;
    if (partial.reveal !== undefined) state.reveal = partial.reveal;
    if (partial.assemble !== undefined) state.assemble = partial.assemble;
    if (partial.az !== undefined) state.az = partial.az;
    if (partial.el !== undefined) state.el = partial.el;
    if (partial.focus !== undefined) state.focus = partial.focus;
    if (partial.weights !== undefined && partial.weights !== null) {
      const src = partial.weights;
      for (let i = 0; i < WORDS; i++) {
        state.weights[i] = clamp01(Number(src[i]) || 0);
      }
    }
  }

  function loadEvaluation(ev) {
    const off = (ev - 1) * WORDS * CELLS;
    heatData.set(data.maps.subarray(off, off + WORDS * CELLS));
    heat.needsUpdate = true;
  }

  function drawReadout(ev, reveal) {
    const roWord = reveal >= 0.5 ? (hover >= 0 ? hover : pinned) : -1;
    if (roWord < 0) {
      roBox.hidden = true;
      return;
    }
    roBox.hidden = false;
    roBox.style.opacity = String(reveal);
    const isPinned = roWord === pinned;
    const isSmall = W < 600;
    const roKey = `${roWord}|${ev}|${isPinned ? 1 : 0}|${isSmall ? 1 : 0}`;
    if (roKey !== shownReadout) {
      shownReadout = roKey;
      const wObj = data.bundle.words[roWord];
      const evObj = data.bundle.evaluations[ev - 1];
      const maxSteps = data.bundle.evaluations[data.count - 1].inference_step;
      const rawMin = data.bundle.maps.raw_min[ev - 1][roWord];
      const rawMax = data.bundle.maps.raw_max[ev - 1][roWord];
      roTitle.textContent = `${wObj.text} · token ${wObj.token_index} · ${MAP}×${MAP}`;
      roMeta.textContent = `DAAM sum · eval ${evObj.evaluation} / ${data.count} · step ${evObj.inference_step} / ${maxSteps}`;
      roScaleMin.textContent = fmt(rawMin);
      roScaleMax.textContent = fmt(rawMax);
      roHint.textContent = isPinned
        ? (isSmall ? 'Tap again to release' : 'Click again or press Esc to release')
        : '';
    }
  }

  function placeCamera(azDeg, elDeg) {
    const az = THREE.MathUtils.degToRad(azDeg);
    const el = THREE.MathUtils.degToRad(Math.max(6, Math.min(80, elDeg)));
    vBack.set(Math.cos(el) * Math.sin(az), Math.sin(el), Math.cos(el) * Math.cos(az));
    vForward.copy(vBack).negate();
    vRight.crossVectors(vForward, WORLD_UP).normalize();
    vUp.crossVectors(vRight, vForward);

    let x0 = Infinity;
    let x1 = -Infinity;
    let y0 = Infinity;
    let y1 = -Infinity;
    let zs = 0;
    for (let i = 0; i < envPts.length; i++) {
      const p = envPts[i];
      const x = p.dot(vRight);
      const y = p.dot(vUp);
      if (x < x0) x0 = x;
      if (x > x1) x1 = x;
      if (y < y0) y0 = y;
      if (y > y1) y1 = y;
      zs += p.dot(vBack);
    }
    const cx = (x0 + x1) * 0.5;
    const cy = (y0 + y1) * 0.5;
    const cz = zs / envPts.length;

    const labelRoom = W < 440 ? 92 : W < 620 ? 104 : 118;
    const availW = Math.max(120, W - labelRoom - 20);
    const availH = Math.max(120, H - 24);
    const tanV = Math.tan(THREE.MathUtils.degToRad(FOV * 0.5));
    const tanH = tanV * (W / H);
    const mw = Math.min(0.94, (availW / W) * 0.94);
    const mh = Math.min(0.92, (availH / H) * 0.92);

    let dist = 0;
    for (let i = 0; i < envPts.length; i++) {
      const p = envPts[i];
      const dz = p.dot(vBack) - cz;
      const dx = Math.abs(p.dot(vRight) - cx) / (tanH * mw) + dz;
      const dy = Math.abs(p.dot(vUp) - cy) / (tanV * mh) + dz;
      if (dx > dist) dist = dx;
      if (dy > dist) dist = dy;
    }

    vTarget.set(0, 0, 0)
      .addScaledVector(vRight, cx)
      .addScaledVector(vUp, cy)
      .addScaledVector(vBack, cz);
    camera.position.copy(vTarget).addScaledVector(vBack, dist);
    camera.lookAt(vTarget);
    camera.setViewOffset(W, H, labelRoom * 0.46, 0, W, H);
    camera.updateMatrixWorld();
  }

  function updateAnchors() {
    for (let w = 0; w < WORDS; w++) {
      const y = layerY[w];
      let bestX = -Infinity;
      let bestY = 0;
      for (let c = 0; c < 4; c++) {
        vProj.set(CORNERS[c][0], y, CORNERS[c][1]).project(camera);
        const sx = ((vProj.x + 1) * 0.5) * W;
        const sy = ((1 - vProj.y) * 0.5) * H;
        if (sx > bestX) {
          bestX = sx;
          bestY = sy;
        }
      }
      hostAnchors[w].x = bestX;
      hostAnchors[w].y = bestY;
    }
  }

  function layoutOverlay(overlay, anchors, boxW, boxH, rightReserve) {
    let maxLabelW = 0;
    let maxAnchorX = -Infinity;
    for (let w = 0; w < WORDS; w++) {
      const it = overlay.items[w];
      if (!it.width) it.width = it.el.offsetWidth;
      if (it.width > maxLabelW) maxLabelW = it.width;
      const a = anchors[w];
      if (a.x > maxAnchorX) maxAnchorX = a.x;
      orderScratch[w] = { it, ax: a.x, ay: a.y, y: a.y };
    }

    orderScratch.sort((u, v) => u.ay - v.ay);

    const colX = Math.max(0, Math.min(boxW - maxLabelW - rightReserve, maxAnchorX + 24));
    const labelX = Math.round(colX + 6);
    // The column starts below the gizmo where the two would meet, as in the U-Net view.
    let topBound = 10;
    if (overlay === primaryOverlay && gizmo.offsetWidth && labelX + maxLabelW > gizmo.offsetLeft - 8) {
      topBound = gizmo.offsetTop + gizmo.offsetHeight + 12;
    }

    // 2-pass vertical de-overlap (gap = 15 px) clamped within [topBound, boxH - 10].
    const botBound = Math.max(topBound, boxH - 10);
    let y = topBound - LABEL_GAP;
    for (let i = 0; i < WORDS; i++) {
      y = Math.max(orderScratch[i].ay, y + LABEL_GAP);
      orderScratch[i].y = y;
    }
    let floor = botBound;
    for (let i = WORDS - 1; i >= 0; i--) {
      orderScratch[i].y = Math.min(orderScratch[i].y, floor);
      floor = orderScratch[i].y - LABEL_GAP;
    }
    if (orderScratch[0].y < topBound) {
      let ceil = topBound;
      for (let i = 0; i < WORDS; i++) {
        orderScratch[i].y = Math.max(orderScratch[i].y, ceil);
        ceil = orderScratch[i].y + LABEL_GAP;
      }
    }

    for (let i = 0; i < WORDS; i++) {
      const u = orderScratch[i];
      u.it.lx = labelX;
      u.it.ly = u.y;
      u.it.ax = u.ax;
      u.it.ay = u.ay;
      u.it.colX = colX;
      u.it.placed = true;
    }
  }

  function paintOverlay(overlay, boxW, boxH, reveal, focus, weights, hoverIdx, pinnedIdx) {
    const op = String(reveal);
    const vis = reveal > 0.001 ? '' : 'hidden';
    overlay.labelsEl.style.opacity = op;
    overlay.svg.style.opacity = op;
    overlay.labelsEl.style.visibility = vis;
    overlay.svg.style.visibility = vis;
    overlay.svg.setAttribute('viewBox', `0 0 ${boxW} ${boxH}`);

    let maxW = 0;
    for (let w = 0; w < WORDS; w++) {
      if (weights[w] > maxW) maxW = weights[w];
    }
    const hasSelection = focus > 0.2 && maxW > 0.01;

    for (let w = 0; w < WORDS; w++) {
      const it = overlay.items[w];
      const isActive = w === hoverIdx || w === pinnedIdx;
      const isSelected = (hasSelection && weights[w] >= 0.35) || isActive;
      const isDim = hasSelection && !isSelected;

      it.el.classList.toggle('is-selected', isSelected);
      it.el.classList.toggle('is-dim', isDim);
      it.el.style.transform = `translate(${it.lx}px, ${Math.round(it.ly - 6)}px)`;

      const startX = Math.min(it.ax + 4, it.colX);
      const kneeX = Math.max(startX, it.colX - 10);
      it.line.setAttribute('stroke', isSelected ? LEADER_SELECTED : isDim ? LEADER_DIM : LEADER_DEFAULT);
      it.line.setAttribute('points', `${startX.toFixed(1)},${it.ay.toFixed(1)} ${kneeX.toFixed(1)},${it.ly.toFixed(1)} ${it.colX.toFixed(1)},${it.ly.toFixed(1)}`);
    }
  }

  function placeOverlay(overlay, anchors, boxW, boxH, reveal, focus, weights, rightReserve, hoverIdx = -1, pinnedIdx = -1) {
    layoutOverlay(overlay, anchors, boxW, boxH, rightReserve);
    paintOverlay(overlay, boxW, boxH, reveal, focus, weights, hoverIdx, pinnedIdx);
  }

  function resizeMirrorCanvas() {
    if (!mirror) return false;
    const mW = mirror.host.clientWidth;
    const mH = mirror.host.clientHeight;
    if (!mW || !mH) return false;
    const bw = Math.max(1, Math.round(mW * DPR));
    const bh = Math.max(1, Math.round(mH * DPR));
    if (mirror.canvas.width !== bw || mirror.canvas.height !== bh) {
      mirror.canvas.width = bw;
      mirror.canvas.height = bh;
    }
    mirror.w = mW;
    mirror.h = mH;
    mirror.dpr = DPR;
    for (let i = 0; i < WORDS; i++) mirror.overlay.items[i].width = 0;
    return true;
  }

  function syncMirror(reveal, focus, weights) {
    if (!mirror) return;
    const mW = mirror.host.clientWidth;
    const mH = mirror.host.clientHeight;
    if (!mW || !mH || !W || !H) return;

    const bw = Math.max(1, Math.round(mW * DPR));
    const bh = Math.max(1, Math.round(mH * DPR));
    if (mirror.canvas.width !== bw || mirror.canvas.height !== bh || mirror.w !== mW || mirror.h !== mH || mirror.dpr !== DPR) {
      mirror.canvas.width = bw;
      mirror.canvas.height = bh;
      mirror.w = mW;
      mirror.h = mH;
      mirror.dpr = DPR;
      for (let i = 0; i < WORDS; i++) mirror.overlay.items[i].width = 0;
    }

    const s = Math.min(mW / W, mH / H);
    const dw = W * s;
    const dh = H * s;
    const ox = (mW - dw) * 0.5;
    const oy = (mH - dh) * 0.5;

    const mctx = mirror.ctx;
    if (mctx) {
      mctx.clearRect(0, 0, bw, bh);
      if (canvas.width > 0 && canvas.height > 0 && reveal > 0.001) {
        mctx.imageSmoothingEnabled = true;
        mctx.imageSmoothingQuality = 'high';
        mctx.drawImage(canvas, 0, 0, canvas.width, canvas.height, ox * DPR, oy * DPR, dw * DPR, dh * DPR);
      }
    }

    for (let w = 0; w < WORDS; w++) {
      mirrorAnchors[w].x = ox + hostAnchors[w].x * s;
      mirrorAnchors[w].y = oy + hostAnchors[w].y * s;
    }
    // Reserve maxLabelW + 14 so label left (colX + 6) + maxLabelW stays >= 8 px inside mW.
    placeOverlay(mirror.overlay, mirrorAnchors, mW, mH, reveal, focus, weights, 14, hover, pinned);
  }

  function attachMirror(mirrorHost) {
    if (disposed) return;
    if (mirror && mirror.host === mirrorHost) return;
    if (mirror) {
      mirror.canvas.remove();
      mirror.overlay.svg.remove();
      mirror.overlay.labelsEl.remove();
      mirror = null;
    }
    if (!mirrorHost) return;

    const mirrorCanvas = document.createElement('canvas');
    mirrorCanvas.className = 'at-mirror-canvas';
    mirrorCanvas.setAttribute('aria-hidden', 'true');
    mirrorHost.append(mirrorCanvas);

    const overlay = createLabelOverlay(mirrorHost, words);
    mirror = {
      host: mirrorHost,
      canvas: mirrorCanvas,
      ctx: mirrorCanvas.getContext('2d'),
      overlay,
      w: 0,
      h: 0,
      dpr: 0,
    };
    resizeMirrorCanvas();
    lastKey = '';
  }

  // On a wide screen the stage column is zoomed (site.css), so the canvas shows larger than its CSS size.
  const pixelRatio = () => Math.min(3, Math.min(window.devicePixelRatio || 1, 2) * (host.currentCSSZoom || 1));

  function resize() {
    if (disposed) return false;
    DPR = pixelRatio();
    renderer.setPixelRatio(DPR);
    lineUniforms.uDpr.value = DPR;

    const w = host.clientWidth;
    const h = host.clientHeight;
    if (!w || !h) return false;

    W = w;
    H = h;
    renderer.setSize(W, H, false);
    renderer.getDrawingBufferSize(lineUniforms.uRes.value);
    for (let i = 0; i < WORDS; i++) primaryOverlay.items[i].width = 0;
    shownReadout = '';
    resizeMirrorCanvas();
    lastKey = '';
    return true;
  }

  // A disc, coloured axis balls with letters, and hollow negatives, sorted by depth (as unet.js drawGizmo).
  function drawGizmo(reveal) {
    gizmo.style.opacity = reveal.toFixed(3);
    const size = gizmo.clientWidth;
    if (!size || reveal <= 0) return;
    const k = size / 112, r = 52 * k, ball = 8.5 * k;
    if (gizmo.width !== Math.round(size * DPR)) { gizmo.width = gizmo.height = Math.round(size * DPR); }
    const g = gizmo.getContext('2d');
    g.setTransform(DPR, 0, 0, DPR, 0, 0);
    g.clearRect(0, 0, size, size);
    const cx = size / 2, cy = size / 2;
    g.beginPath(); g.arc(cx, cy, r, 0, Math.PI * 2);
    g.fillStyle = GZ.disc; g.fill();
    g.lineWidth = 1; g.strokeStyle = GZ.ring; g.stroke();
    const items = [];
    for (const [n, v, col] of GZ_AXES) {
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

  function render() {
    if (disposed || lost) return false;
    const curDpr = pixelRatio();
    if (!W || !H || host.clientWidth !== W || host.clientHeight !== H || curDpr !== DPR) {
      if (!resize()) return false;
    }

    const ev = Math.min(EVALS, Math.max(1, Math.round(state.evaluation)));
    const reveal = clamp01(state.reveal);
    const assemble = clamp01(state.assemble);
    const focus = clamp01(state.focus);
    const effAz = state.az + dragAz;
    const effEl = Math.max(6, Math.min(80, state.el + dragEl));
    const weights = state.weights;
    const mW = mirror ? mirror.host.clientWidth : 0;
    const mH = mirror ? mirror.host.clientHeight : 0;
    let mouseKey = '';
    if (mouse) {
      const r = host.getBoundingClientRect();
      mouseKey = `${Math.round(mouse.x)},${Math.round(mouse.y)},${Math.round(r.left)},${Math.round(r.top)}`;
    }

    const baseKey = [
      ev, q(reveal), q(assemble), q(effAz), q(effEl), q(focus),
      q(weights[0]), q(weights[1]), q(weights[2]), q(weights[3]),
      q(weights[4]), q(weights[5]), q(weights[6]),
      q(dragAz), q(dragEl), pinned, mouseKey,
      W, H, DPR, mW, mH,
    ].join('|');
    const key = `${baseKey}|${hover}`;
    if (key === lastKey) return false;

    if (ev !== shownEval) {
      loadEvaluation(ev);
      shownEval = ev;
    }

    // Smooth vertical stack heights with non-crossing selection lift.
    const t = assemble * assemble * (3 - 2 * assemble);
    for (let w = 0; w < WORDS; w++) {
      const slot = WORDS - 1 - w;
      const yPacked = 0.06 + slot * 0.032;
      const yExploded = 0.42 + slot * 0.33;
      let y = lerp(yPacked, yExploded, t);
      if (focus > 0) {
        for (let k = 0; k < WORDS; k++) {
          const wk = weights[k];
          if (wk <= 0) continue;
          const kSlot = WORDS - 1 - k;
          if (slot === kSlot) y += 0.14 * wk * focus;
          else if (slot > kSlot) y += 0.09 * wk * focus;
        }
      }
      layerY[w] = y;
      layers[w].group.position.y = y;
    }

    placeCamera(effAz, effEl);
    scene.updateMatrixWorld();
    hasRendered = true;
    updateAnchors();
    layoutOverlay(primaryOverlay, hostAnchors, W, H, 10);

    // Stationary-pointer re-pick when scroll moves layers under a resting mouse.
    if (reveal < 0.5) {
      if (hover >= 0) {
        hover = -1;
        host.dataset.hover = '';
      }
    } else if (mouse && !dragging) {
      const hitW = layerAt(mouse.x, mouse.y);
      if (hitW !== hover) {
        hover = hitW;
        host.dataset.hover = hitW >= 0 ? words[hitW] : '';
      }
    }
    lastKey = `${baseKey}|${hover}`;

    // Update base plinth, image plane, and frame lines.
    plinthUniforms.uA.value = reveal;
    const idx = ev - 1;
    baseUniforms.uTile.value.set(idx % COLS, Math.floor(idx / COLS));
    baseUniforms.uFocus.value = focus;
    baseUniforms.uAlpha.value = reveal;
    baseWeights.set(weights);

    baseLines.reset();
    const yBot = -PLINTH_H;
    const edgeA = 0.9 * reveal;
    const frameR = lerp(COL_BASE_FRAME[0], COL_BRONZE[0], focus);
    const frameG = lerp(COL_BASE_FRAME[1], COL_BRONZE[1], focus);
    const frameB = lerp(COL_BASE_FRAME[2], COL_BRONZE[2], focus);
    for (let i = 0; i < 4; i++) {
      const a = CORNERS[i];
      const b = CORNERS[(i + 1) % 4];
      baseLines.add(a[0], yBot, a[1], b[0], yBot, b[1], COL_EDGE[0], COL_EDGE[1], COL_EDGE[2], edgeA, 1.0);
      baseLines.add(a[0], BASE_Y, a[1], a[0], yBot, a[1], COL_EDGE[0], COL_EDGE[1], COL_EDGE[2], edgeA, 1.0);
      baseLines.add(a[0], BASE_Y, a[1], b[0], BASE_Y, b[1], frameR, frameG, frameB, reveal, 1.4);
    }
    baseLines.commit();

    // Vertical projection drop guides from lifted word layer(s) to base plane.
    dropLines.reset();
    if (focus > 0 && reveal > 0.001) {
      for (let w = 0; w < WORDS; w++) {
        const wf = weights[w] * focus;
        if (wf <= 0.02) continue;
        const a = 0.22 * wf * reveal;
        const yTop = layerY[w];
        for (let c = 0; c < 4; c++) {
          const cx = CORNERS[c][0];
          const cz = CORNERS[c][1];
          dropLines.add(cx, yTop, cz, cx, 0.002, cz, COL_BRONZE[0], COL_BRONZE[1], COL_BRONZE[2], a, 1.0);
        }
      }
    }
    dropLines.commit();

    // Update each word layer heatmap uniforms and screen-space border.
    const stackBorderA = 0.82 * (0.25 + 0.75 * t);
    for (let w = 0; w < WORDS; w++) {
      const layer = layers[w];
      const sw = weights[w];
      layer.uniforms.uFocus.value = focus;
      layer.uniforms.uSel.value = sw;
      layer.uniforms.uAlpha.value = reveal;

      const bw = lerp(1.1, lerp(1.0, 1.8, sw), focus);
      const br = lerp(COL_LAYER_EDGE[0], lerp(COL_EDGE[0], COL_BRONZE[0], sw), focus);
      const bg = lerp(COL_LAYER_EDGE[1], lerp(COL_EDGE[1], COL_BRONZE[1], sw), focus);
      const bb = lerp(COL_LAYER_EDGE[2], lerp(COL_EDGE[2], COL_BRONZE[2], sw), focus);
      const ba = lerp(stackBorderA, lerp(0.26, 1.0, sw), focus) * reveal;

      layer.lines.reset();
      for (let i = 0; i < 4; i++) {
        const a = CORNERS[i];
        const b = CORNERS[(i + 1) % 4];
        layer.lines.add(a[0], 0, a[1], b[0], 0, b[1], br, bg, bb, ba, bw);
      }
      layer.lines.commit();
    }

    // Bronze highlight frame for hovered and pinned layers.
    highlight.reset();
    if (reveal > 0.01) {
      const activeSet = new Set([hover, pinned].filter((w) => w >= 0));
      for (const w of activeSet) {
        const y = layerY[w];
        for (let i = 0; i < 4; i++) {
          const a = CORNERS[i];
          const b = CORNERS[(i + 1) % 4];
          highlight.add(a[0], y, a[1], b[0], y, b[1], COL_BRONZE[0], COL_BRONZE[1], COL_BRONZE[2], reveal, 1.8);
        }
      }
    }
    highlight.commit();

    drawReadout(ev, reveal);
    renderer.render(scene, camera);
    drawGizmo(reveal);

    paintOverlay(primaryOverlay, W, H, reveal, focus, weights, hover, pinned);
    syncMirror(reveal, focus, weights);
    return true;
  }

  const onContextLost = (ev) => {
    ev.preventDefault();
    lost = true;
  };
  const onContextRestored = () => {
    if (disposed) return;
    lost = false;
    lastKey = '';
    shownEval = 0;
    atlas.needsUpdate = true;
    heat.needsUpdate = true;
  };
  canvas.addEventListener('webglcontextlost', onContextLost);
  canvas.addEventListener('webglcontextrestored', onContextRestored);

  if (document.fonts && document.fonts.ready) {
    document.fonts.ready.then(() => {
      if (disposed) return;
      for (let i = 0; i < WORDS; i++) primaryOverlay.items[i].width = 0;
      if (mirror) {
        for (let i = 0; i < WORDS; i++) mirror.overlay.items[i].width = 0;
      }
      lastKey = '';
    });
  }

  function dispose() {
    if (disposed) return;
    disposed = true;
    lost = true;
    if (localRaf) {
      cancelAnimationFrame(localRaf);
      localRaf = 0;
    }
    canvas.removeEventListener('webglcontextlost', onContextLost);
    canvas.removeEventListener('webglcontextrestored', onContextRestored);
    if (interactive) {
      host.removeEventListener('pointerdown', onPointerDown);
      host.removeEventListener('pointermove', onPointerMove);
      host.removeEventListener('pointerup', onPointerEnd);
      host.removeEventListener('pointercancel', onPointerEnd);
      host.removeEventListener('pointerleave', onPointerLeave);
      document.removeEventListener('keydown', onKeyDown);
      host.classList.remove('is-interactive', 'is-dragging');
      delete host.dataset.hover;
      delete host.dataset.pinned;
    }

    renderer.dispose();
    plinthGeo.dispose();
    plinthMat.dispose();
    planeGeo.dispose();
    baseMat.dispose();
    baseLines.dispose();
    dropLines.dispose();
    highlight.dispose();
    for (let w = 0; w < WORDS; w++) {
      layers[w].mat.dispose();
      layers[w].lines.dispose();
    }
    segGeo.dispose();
    atlas.dispose();
    heat.dispose();

    canvas.remove();
    roBox.remove();
    primaryOverlay.svg.remove();
    primaryOverlay.labelsEl.remove();
    if (mirror) {
      mirror.canvas.remove();
      mirror.overlay.svg.remove();
      mirror.overlay.labelsEl.remove();
      mirror = null;
    }
  }

  resize();
  return { canvas, set, setPinned, attachMirror, resize, render, dispose };
}
