// Word Attribution 3D Word Layer Stack view: one Three.js WebGL context showing the predicted image
// on an architectural plinth with seven translucent bicubic DAAM jet heatmap layers stacked above it,
// screen-space ribbon edges, vertical projection guides, edge labels with SVG leaders, and an optional
// 2D-canvas + native-DOM mirror for Caliper Web. Renders strictly on demand; no internal rAF loop.
import * as THREE from 'three';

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

const LEADER_DEFAULT = '#3a3834';
const LEADER_SELECTED = '#b38b59';
const LEADER_DIM = 'rgba(58,56,52,0.38)';

const STYLE = `
.at-canvas, .at-mirror-canvas { position: absolute; inset: 0; width: 100%; height: 100%; display: block; pointer-events: none; }
.at-leaders { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; overflow: visible; }
.at-labels { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; overflow: hidden; }
.at-wlabel { position: absolute; left: 0; top: 0; white-space: nowrap; font: 12px/1 "Plex Condensed", -apple-system, "Helvetica Neue", sans-serif; letter-spacing: .02em; color: #c8c4bc; }
.at-wlabel.is-selected { color: #b38b59; }
.at-wlabel.is-dim { color: rgba(165, 164, 162, 0.36); }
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

// ---- Loading ----

async function fetchOk(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r;
}

async function decodeFrames(blob) {
  if (typeof createImageBitmap === 'function') {
    try {
      return await createImageBitmap(blob, {
        colorSpaceConversion: 'none',
        premultiplyAlpha: 'none',
        imageOrientation: 'none',
      });
    } catch {
      // Fall back to HTMLImageElement if createImageBitmap options are unsupported.
    }
  }
  const url = URL.createObjectURL(blob);
  try {
    const img = new Image();
    img.decoding = 'async';
    img.src = url;
    if (typeof img.decode === 'function') {
      await img.decode();
    } else {
      await new Promise((resolve, reject) => {
        img.onload = () => resolve();
        img.onerror = () => reject(new Error('frames.jpg: decode failed'));
      });
    }
    return img;
  } finally {
    URL.revokeObjectURL(url);
  }
}

export async function loadAttribution(baseUrl) {
  const base = new URL(baseUrl, typeof document === 'undefined' ? undefined : document.baseURI);
  const [bundle, mapBuf, frameBlob] = await Promise.all([
    fetchOk(new URL('bundle.json?v=202611300610', base)).then((r) => r.json()),
    fetchOk(new URL('maps.bin?v=202611300610', base)).then((r) => r.arrayBuffer()),
    fetchOk(new URL('frames.jpg?v=202611300610', base)).then((r) => r.blob()),
  ]);
  const expectedBytes = EVALS * WORDS * CELLS;
  if (mapBuf.byteLength !== expectedBytes) {
    throw new Error(`maps.bin: ${mapBuf.byteLength} bytes, expected ${expectedBytes}`);
  }
  const shape = bundle.maps && bundle.maps.shape;
  const fr = bundle.frames;
  if (!Array.isArray(bundle.words) || bundle.words.length !== WORDS
    || !Array.isArray(bundle.evaluations) || bundle.evaluations.length !== EVALS
    || !shape || shape.join() !== [EVALS, WORDS, MAP, MAP].join()
    || !fr || fr.tile !== TILE || fr.columns !== COLS || fr.rows !== ROWS || fr.count !== EVALS) {
    throw new Error('bundle.json: unexpected shape');
  }
  const frames = await decodeFrames(frameBlob);
  const fw = frames.naturalWidth || frames.width;
  const fh = frames.naturalHeight || frames.height;
  if (fw !== COLS * TILE || fh !== ROWS * TILE) {
    throw new Error(`frames.jpg: decoded ${fw}x${fh}`);
  }
  return {
    bundle,
    words: bundle.words.map((w) => w.text),
    count: EVALS,
    maps: new Uint8Array(mapBuf),
    frames,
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

    items.push({ w, el, line, width: 0 });
  }
  container.append(svg, labelsEl);
  return { svg, labelsEl, items };
}

// ---- View ----

export function createAttributionView(host, data) {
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
    layers.push({ w, slot, group, uniforms, mat, lines });
  }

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
  let lost = false;
  let disposed = false;
  let mirror = null;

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

  function placeOverlay(overlay, anchors, boxW, boxH, reveal, focus, weights, rightReserve) {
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

    // 2-pass vertical de-overlap (gap = 15 px) clamped within [10, boxH - 10].
    const topBound = 10;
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

    const colX = Math.max(0, Math.min(boxW - maxLabelW - rightReserve, maxAnchorX + 24));
    const labelX = Math.round(colX + 6);

    for (let i = 0; i < WORDS; i++) {
      const u = orderScratch[i];
      const w = u.it.w;
      const isSelected = hasSelection && weights[w] >= 0.35;
      const isDim = hasSelection && !isSelected;

      u.it.el.classList.toggle('is-selected', isSelected);
      u.it.el.classList.toggle('is-dim', isDim);
      u.it.el.style.transform = `translate(${labelX}px, ${Math.round(u.y - 6)}px)`;

      const startX = Math.min(u.ax + 4, colX);
      const kneeX = Math.max(startX, colX - 10);
      u.it.line.setAttribute('stroke', isSelected ? LEADER_SELECTED : isDim ? LEADER_DIM : LEADER_DEFAULT);
      u.it.line.setAttribute('points', `${startX.toFixed(1)},${u.ay.toFixed(1)} ${kneeX.toFixed(1)},${u.y.toFixed(1)} ${colX.toFixed(1)},${u.y.toFixed(1)}`);
    }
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
    placeOverlay(mirror.overlay, mirrorAnchors, mW, mH, reveal, focus, weights, 14);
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

  function resize() {
    if (disposed) return false;
    DPR = Math.min(window.devicePixelRatio || 1, 2);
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
    resizeMirrorCanvas();
    lastKey = '';
    return true;
  }

  function render() {
    if (disposed || lost) return false;
    const curDpr = Math.min(window.devicePixelRatio || 1, 2);
    if (!W || !H || host.clientWidth !== W || host.clientHeight !== H || curDpr !== DPR) {
      if (!resize()) return false;
    }

    const ev = Math.min(EVALS, Math.max(1, Math.round(state.evaluation)));
    const reveal = clamp01(state.reveal);
    const assemble = clamp01(state.assemble);
    const focus = clamp01(state.focus);
    const az = state.az;
    const el = Math.max(6, Math.min(80, state.el));
    const weights = state.weights;
    const mW = mirror ? mirror.host.clientWidth : 0;
    const mH = mirror ? mirror.host.clientHeight : 0;

    const key = [
      ev, q(reveal), q(assemble), q(az), q(el), q(focus),
      q(weights[0]), q(weights[1]), q(weights[2]), q(weights[3]),
      q(weights[4]), q(weights[5]), q(weights[6]),
      W, H, DPR, mW, mH,
    ].join('|');
    if (key === lastKey) return false;
    lastKey = key;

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

    placeCamera(az, el);
    renderer.render(scene, camera);

    updateAnchors();
    placeOverlay(primaryOverlay, hostAnchors, W, H, reveal, focus, weights, 10);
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
    canvas.removeEventListener('webglcontextlost', onContextLost);
    canvas.removeEventListener('webglcontextrestored', onContextRestored);

    renderer.dispose();
    plinthGeo.dispose();
    plinthMat.dispose();
    planeGeo.dispose();
    baseMat.dispose();
    baseLines.dispose();
    dropLines.dispose();
    for (let w = 0; w < WORDS; w++) {
      layers[w].mat.dispose();
      layers[w].lines.dispose();
    }
    segGeo.dispose();
    atlas.dispose();
    heat.dispose();

    canvas.remove();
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
  return { canvas, set, attachMirror, resize, render, dispose };
}
