// Word Attribution view: one Three.js canvas that draws the predicted image of an evaluation, the heat
// of seven word maps blended into it, and particles that flow from the word chips to where each map is hot.
// Nothing here animates by time. The page sets the state and calls render().
import * as THREE from 'three';

export const WORD_COLORS = ['#b38b59', '#e4572e', '#4fae7a', '#4a6ee0', '#2bb3b1', '#e8e0d0', '#a678e0'];

const WORDS = 7, MAP = 64, CELLS = MAP * MAP;           // 7 words, 64 x 64 maps
const EVALS = 51, TILE = 256, COLS = 8, ROWS = 7;       // atlas: 8 columns of 256 px tiles
const PER_WORD = 600, COUNT = PER_WORD * WORDS;         // particles
const MAX_DELAY = 0.45, DIMMED = 0.06, FADED = 0.12;    // per-particle delay, heat dim, particle fade
const PARAMS = { sharpness: 1.5, dominance: 6.0, gain: 1.15, veil: 0.5, desat: 0.6, cover: 0.85 };

// ---- Loading ----

async function fetchOk(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r;
}

export async function loadAttribution(baseUrl) {
  const base = new URL(baseUrl, typeof document === 'undefined' ? undefined : document.baseURI);
  const [bundle, mapBuf, frameBlob] = await Promise.all([
    fetchOk(new URL('bundle.json', base)).then((r) => r.json()),
    fetchOk(new URL('maps.bin', base)).then((r) => r.arrayBuffer()),
    fetchOk(new URL('frames.jpg', base)).then((r) => r.blob()),
  ]);
  if (mapBuf.byteLength !== EVALS * WORDS * CELLS) {
    throw new Error(`maps.bin: ${mapBuf.byteLength} bytes, expected ${EVALS * WORDS * CELLS}`);
  }
  const shape = bundle.maps && bundle.maps.shape;
  const fr = bundle.frames;
  if (!Array.isArray(bundle.words) || bundle.words.length !== WORDS || !shape
    || shape.join() !== [EVALS, WORDS, MAP, MAP].join() || !fr || fr.tile !== TILE
    || fr.columns !== COLS || fr.count !== EVALS || !Array.isArray(bundle.evaluations)
    || bundle.evaluations.length !== EVALS) {
    throw new Error('bundle.json: unexpected shape');
  }
  // No colour conversion, no alpha change and no flip: the shader reads the pixels as stored.
  const frames = await createImageBitmap(frameBlob,
    { colorSpaceConversion: 'none', premultiplyAlpha: 'none', imageOrientation: 'none' });
  if (frames.width !== COLS * TILE || frames.height !== ROWS * TILE) {
    throw new Error(`frames.jpg: decoded ${frames.width}x${frames.height}`);
  }
  return {
    bundle,
    words: bundle.words.map((w, i) => ({ text: w.text, color: WORD_COLORS[i] })),
    count: EVALS,
    maps: new Uint8Array(mapBuf),
    frames,
  };
}

// ---- Shaders ----

const OVER = { transparent: true, depthTest: false, depthWrite: false, blending: THREE.CustomBlending,
  blendEquation: THREE.AddEquation, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor,
  blendSrcAlpha: THREE.OneFactor, blendDstAlpha: THREE.OneMinusSrcAlphaFactor };

const IMAGE_VERT = /* glsl */`
uniform vec4 uRect;                   // image x, y, w, h in CSS px
out vec2 vUv;                         // image coordinate, (0,0) is the top left
void main() {
  vUv = vec2(uv.x, 1.0 - uv.y);
  vec2 px = uRect.xy + vec2(position.x + 0.5, 0.5 - position.y) * uRect.zw;
  gl_Position = projectionMatrix * vec4(px, 0.0, 1.0);
}`;

const IMAGE_FRAG = /* glsl */`
precision highp float;
uniform sampler2D uFrame;             // atlas, row 0 at the top
uniform sampler2D uHeat;              // 64 x 448, word i in rows 64 i .. 64 i + 63
uniform vec2 uTile;                   // tile column, tile row
uniform vec2 uAtlas;                  // atlas size in px
uniform int uSelected;
uniform float uDimmed, uSharpness, uDominance, uGain, uVeil, uDesat, uCover, uReveal;
uniform vec3 uPalette[7];
in vec2 vUv;
out vec4 fragColor;

// Heat of word i at uv: bilinear, clamped so it never reads the next word's map.
float heatAt(int i, vec2 uv) {
  vec2 t = clamp(uv * 64.0, 0.5, 63.5);
  return texture(uHeat, vec2(t.x / 64.0, (t.y + 64.0 * float(i)) / 448.0)).r;
}

void main() {
  vec2 texel = uTile * 256.0 + clamp(vUv * 256.0, 0.5, 255.5);   // half texel inset
  vec3 rgb = texture(uFrame, texel / uAtlas).rgb;

  // Same blend as draw.wgsl
  vec3 sumC = vec3(0.0);
  float sumV = 0.0, maxW = 0.0;
  for (int i = 0; i < 7; i++) {
    float h = heatAt(i, vUv);
    float k = (uSelected < 0 || i == uSelected) ? 1.0 : uDimmed;
    float w = k * pow(h, uSharpness);
    float v = pow(w, uDominance);
    sumC += uPalette[i] * v;
    sumV += v;
    maxW = max(maxW, w);
  }
  vec3 color = sumC / max(sumV, 1e-20);
  float glow = clamp(maxW * uGain, 0.0, 1.0);
  float l = dot(rgb, vec3(0.2126, 0.7152, 0.0722));
  vec3 base = mix(rgb, vec3(l), uDesat) * (1.0 - uVeil);
  vec3 lit = color * (0.45 + 0.9 * l);
  vec3 o = clamp(base + (lit - base) * glow * uCover, 0.0, 1.0);

  fragColor = vec4(o * uReveal, uReveal);                         // premultiplied
}`;

const DOT_VERT = /* glsl */`
uniform vec2 uChip[7];                // chip centres in CSS px
uniform vec3 uPalette[7];
uniform float uFlow, uFocus, uPointSize;
uniform int uSelected;
in vec3 aParam;                       // word index, delay, bend
out vec3 vColor;
out float vAlpha;
void main() {
  int word = int(aParam.x + 0.5);
  vec2 a = uChip[word];
  vec2 b = position.xy;               // target, from the CPU
  float raw = clamp((uFlow - aParam.y) / (1.0 - ${MAX_DELAY.toFixed(2)}), 0.0, 1.0);
  float p = smoothstep(0.0, 1.0, raw);
  vec2 d = b - a;
  vec2 c = a + d * 0.5 + vec2(-d.y, d.x) * aParam.z;              // control point, bent off the straight line
  vec2 px = (1.0 - p) * (1.0 - p) * a + 2.0 * (1.0 - p) * p * c + p * p * b;
  float k = (uSelected < 0 || word == uSelected) ? 1.0 : mix(1.0, ${FADED.toFixed(2)}, uFocus);
  vColor = uPalette[word];
  vAlpha = 0.75 * k * smoothstep(0.0, 0.12, raw);                 // invisible at progress 0
  gl_Position = projectionMatrix * vec4(px, 0.0, 1.0);
  gl_PointSize = uPointSize;
}`;

const DOT_FRAG = /* glsl */`
precision highp float;
in vec3 vColor;
in float vAlpha;
out vec4 fragColor;
void main() {
  float r = length(gl_PointCoord - 0.5) * 2.0;
  float a = vAlpha * smoothstep(1.0, 0.35, r);                    // soft round dot
  fragColor = vec4(vColor * a, a);                                // premultiplied
}`;

// ---- Helpers ----

function hexVec(hex) {
  const n = parseInt(hex.slice(1), 16);
  return new THREE.Vector3(((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255);
}

// Small deterministic PRNG (mulberry32), so the particles are the same on every load.
function prng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6D2B79F5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const q = (v) => Math.round(v * 1e5) / 1e5;

// ---- View ----

export function createAttributionView(host, data) {
  const DPR = Math.min(window.devicePixelRatio || 1, 2);
  const canvas = document.createElement('canvas');
  canvas.setAttribute('aria-hidden', 'true');
  canvas.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;pointer-events:none;display:block';
  host.appendChild(canvas);

  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, premultipliedAlpha: true,
    powerPreference: 'low-power' });
  renderer.setPixelRatio(DPR);
  renderer.setClearColor(0x000000, 0);
  renderer.outputColorSpace = THREE.LinearSRGBColorSpace;          // the shaders write the final values
  const scene = new THREE.Scene();
  const camera = new THREE.OrthographicCamera(0, 1, 0, 1, -1, 1);   // CSS px, y down

  const palette = WORD_COLORS.map(hexVec);

  // Atlas and heat textures.
  const atlas = new THREE.Texture(data.frames);
  atlas.colorSpace = THREE.NoColorSpace;
  atlas.minFilter = atlas.magFilter = THREE.LinearFilter;
  atlas.generateMipmaps = false;
  atlas.flipY = false;                                              // row 0 of the bitmap is the image top
  atlas.premultiplyAlpha = false;
  atlas.needsUpdate = true;

  const heatData = new Uint8Array(WORDS * CELLS);
  const heat = new THREE.DataTexture(heatData, MAP, MAP * WORDS, THREE.RedFormat, THREE.UnsignedByteType);
  heat.colorSpace = THREE.NoColorSpace;
  heat.minFilter = heat.magFilter = THREE.LinearFilter;
  heat.generateMipmaps = false;
  heat.flipY = false;
  heat.unpackAlignment = 1;
  heat.needsUpdate = true;

  // Image quad.
  const U = {
    uFrame: { value: atlas }, uHeat: { value: heat },
    uRect: { value: new THREE.Vector4() }, uTile: { value: new THREE.Vector2() },
    uAtlas: { value: new THREE.Vector2(COLS * TILE, ROWS * TILE) },
    uSelected: { value: -1 }, uDimmed: { value: 1 },
    uSharpness: { value: PARAMS.sharpness }, uDominance: { value: PARAMS.dominance }, uGain: { value: PARAMS.gain },
    uVeil: { value: 0 }, uDesat: { value: 0 }, uCover: { value: 0 }, uReveal: { value: 0 },
    uPalette: { value: palette },
    uChip: { value: Array.from({ length: WORDS }, () => new THREE.Vector2()) },
    uFlow: { value: 0 }, uFocus: { value: 0 }, uPointSize: { value: 2.6 * DPR },
  };
  const quadGeometry = new THREE.PlaneGeometry(1, 1);
  const quad = new THREE.Mesh(quadGeometry, new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3, uniforms: U, vertexShader: IMAGE_VERT, fragmentShader: IMAGE_FRAG,
    side: THREE.DoubleSide, ...OVER,
  }));
  quad.frustumCulled = false;
  quad.renderOrder = 0;
  scene.add(quad);

  // Particles. Per-particle constants are fixed at creation: word, stratified u, cell jitter, delay, bend.
  const targets = new Float32Array(COUNT * 3);                      // CSS px target in x and y (position attribute)
  const param = new Float32Array(COUNT * 3);                        // word index, delay, bend
  const us = new Float32Array(COUNT);
  const jitter = new Float32Array(COUNT * 2);
  const rand = prng(0x5eed);
  for (let w = 0; w < WORDS; w++) {
    for (let j = 0; j < PER_WORD; j++) {
      const n = w * PER_WORD + j;
      us[n] = (j + rand()) / PER_WORD;
      jitter[n * 2] = rand() - 0.5;
      jitter[n * 2 + 1] = rand() - 0.5;
      param[n * 3] = w;
      param[n * 3 + 1] = rand() * MAX_DELAY;
      param[n * 3 + 2] = (rand() < 0.5 ? -1 : 1) * (0.12 + rand() * 0.28);
    }
  }
  const dotGeometry = new THREE.BufferGeometry();
  dotGeometry.setAttribute('position', new THREE.BufferAttribute(targets, 3));
  dotGeometry.setAttribute('aParam', new THREE.BufferAttribute(param, 3));
  const dots = new THREE.Points(dotGeometry, new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3, uniforms: U, vertexShader: DOT_VERT, fragmentShader: DOT_FRAG, ...OVER,
  }));
  dots.frustumCulled = false;
  dots.renderOrder = 1;
  scene.add(dots);

  // ---- State ----
  const state = { evaluation: 1, reveal: 0, heat: 0, flow: 0, selected: -1, focus: 0 };
  let layout = null;
  let W = 0, H = 0;
  let lastKey = '';
  let lost = false;
  let shownEval = 0;          // evaluation that the heat texture and the target cache hold
  let mappedLayout = null;    // layout that the target positions were built for
  const cdf = new Float64Array(CELLS);
  const cell = new Float32Array(COUNT * 2);                         // targets in map space, 0..1

  function layoutView(next) {
    layout = next;
    if (layout) {
      const { x, y, w, h } = layout.image;
      U.uRect.value.set(x, y, w, h);
      layout.chips.forEach((c, i) => U.uChip.value[i].set(c.x + c.w / 2, c.y + c.h / 2));
    }
  }

  function set(next) {
    for (const k in next) if (k in state && next[k] !== undefined) state[k] = next[k];
  }

  // Heat texture and particle targets for one evaluation (inverse CDF of each word's map).
  function loadEvaluation(e) {
    const off = (e - 1) * WORDS * CELLS;
    heatData.set(data.maps.subarray(off, off + WORDS * CELLS));
    heat.needsUpdate = true;
    for (let w = 0; w < WORDS; w++) {
      const m = data.maps.subarray(off + w * CELLS, off + (w + 1) * CELLS);
      let total = 0;
      for (let i = 0; i < CELLS; i++) { total += m[i] / 255; cdf[i] = total; }
      for (let j = 0; j < PER_WORD; j++) {
        const n = w * PER_WORD + j;
        const goal = us[n] * total;
        let lo = 0, hi = CELLS - 1;
        while (lo < hi) { const mid = (lo + hi) >> 1; if (cdf[mid] >= goal) hi = mid; else lo = mid + 1; }
        cell[n * 2] = ((lo % MAP) + 0.5 + jitter[n * 2]) / MAP;
        cell[n * 2 + 1] = (Math.floor(lo / MAP) + 0.5 + jitter[n * 2 + 1]) / MAP;
      }
    }
  }

  function mapTargets() {
    const { x, y, w, h } = layout.image;
    for (let n = 0; n < COUNT; n++) {
      targets[n * 3] = x + cell[n * 2] * w;
      targets[n * 3 + 1] = y + cell[n * 2 + 1] * h;
    }
    dotGeometry.attributes.position.needsUpdate = true;
  }

  function resize() {
    const w = host.clientWidth, h = host.clientHeight;
    if (!w || !h) return false;
    W = w; H = h;
    renderer.setSize(w, h, false);
    camera.left = 0; camera.right = w; camera.top = 0; camera.bottom = h;
    camera.updateProjectionMatrix();
    return true;
  }

  function render() {
    if (lost || !layout) return false;
    if (!W || !H) resize();
    if (!W || !H) return false;
    const s = state;
    const e = Math.min(EVALS, Math.max(1, Math.round(s.evaluation)));
    const L = layout.image;
    const key = [e, q(s.reveal), q(s.heat), q(s.flow), s.selected, q(s.focus), W, H, DPR, L.x, L.y, L.w, L.h,
      layout.chips.map((c) => `${c.x},${c.y},${c.w},${c.h}`).join(';')].join('|');
    if (key === lastKey) return false;
    lastKey = key;

    if (e !== shownEval) { loadEvaluation(e); shownEval = e; mappedLayout = null; }
    const layoutKey = `${e}|${L.x}|${L.y}|${L.w}|${L.h}`;
    if (mappedLayout !== layoutKey) { mapTargets(); mappedLayout = layoutKey; }

    const t = e - 1;
    U.uTile.value.set(t % COLS, Math.floor(t / COLS));
    U.uSelected.value = s.selected;
    U.uDimmed.value = 1 + (DIMMED - 1) * s.focus;                    // mix(1, dimmed, focus)
    U.uVeil.value = PARAMS.veil * s.heat;
    U.uDesat.value = PARAMS.desat * s.heat;
    U.uCover.value = PARAMS.cover * s.heat;
    U.uReveal.value = s.reveal;
    U.uFlow.value = s.flow;
    U.uFocus.value = s.focus;
    renderer.render(scene, camera);
    return true;
  }

  canvas.addEventListener('webglcontextlost', (ev) => { ev.preventDefault(); lost = true; });
  canvas.addEventListener('webglcontextrestored', () => { lost = false; lastKey = ''; shownEval = 0; });

  function dispose() {
    renderer.dispose();
    quadGeometry.dispose();
    dotGeometry.dispose();
    quad.material.dispose();
    dots.material.dispose();
    atlas.dispose();
    heat.dispose();
    canvas.remove();
    lost = true;
  }

  resize();
  return { canvas, layout: layoutView, set, render, resize, dispose };
}
