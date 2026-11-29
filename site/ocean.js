// Ocean backdrop: a descent from reef water to the deep, with bioluminescent plankton that flares
// when disturbed. The CSS gradient on the root element is the fallback when WebGL is missing.
import * as THREE from 'three';
import { createSounding } from './sounding.js';

// Total descent in world units from the top of the page to the bottom.
const SINK_TOTAL = 22;
const MAX_POINTS = 40000;
// Plankton depth range in world units. Nothing sits nearer than NEAR, so no point is ever on the lens.
const NEAR = 4, FAR = 18;
const TRAIL_SIZE = 32;
const TRAIL_LIFE = 1.6;
// Sea surface seen from below: the camera starts SURF_H0 units under it, looking up PITCH0 radians.
// The pitch eases to level by sink PITCH_END, and the surface fades out between sink FADE_A and FADE_B.
const SURF_H0 = 4, PITCH0 = THREE.MathUtils.degToRad(30), PITCH_END = 4, FADE_A = 3, FADE_B = 6;

// Fathom marks of a hand lead line (2, 3, 5, 7 and 10 fathoms are its first five marks), one per section.
const MARKS = [
  { id: 'stir-the-water', fathom: 2 }, { id: 'currents', fathom: 3 }, { id: 'schools', fathom: 5 },
  { id: 'reef', fathom: 7 }, { id: 'start', fathom: 10 },
];

// Section presets. Values blend between section anchors while scrolling.
const PRESETS = {
  hero:     { density: 1.0,  twinkle: 0.8, curX: 0.035, curY: 0.004,  swell: 1.0, light: 1.0, patch: 0.2, sens: 1.0 },
  stir:     { density: 0.9,  twinkle: 1.0, curX: 0.025, curY: 0.006,  swell: 0.4, light: 0.3, patch: 0.2, sens: 1.3 },
  currents: { density: 0.8,  twinkle: 0.5, curX: 0.22,  curY: -0.015, swell: 0.1, light: 0.0, patch: 0.1, sens: 1.0 },
  schools:  { density: 0.7,  twinkle: 0.6, curX: 0.04,  curY: 0.01,   swell: 0.0, light: 0.0, patch: 1.0, sens: 1.0 },
  reef:     { density: 0.45, twinkle: 0.5, curX: 0.015, curY: 0.0,    swell: 0.0, light: 0.0, patch: 0.4, sens: 1.0 },
  start:    { density: 0.3,  twinkle: 0.4, curX: 0.01,  curY: 0.0,    swell: 0.0, light: 0.0, patch: 0.3, sens: 0.9 },
  floor:    { density: 0.22, twinkle: 0.4, curX: 0.01,  curY: 0.0,    swell: 0.0, light: 0.0, patch: 0.3, sens: 0.9 },
};
const PRESET_KEYS = Object.keys(PRESETS.hero);

const canvas = document.querySelector('.ocean-canvas');
const oceanEl = document.querySelector('.ocean');
function start() {
  let renderer;
  try {
    const gl = canvas.getContext('webgl2', {
      antialias: false, alpha: false, depth: false, stencil: false, powerPreference: 'low-power',
    });
    if (!gl) return;
    renderer = new THREE.WebGLRenderer({ canvas, context: gl });
  } catch (e) {
    return;
  }

  const FOV = 50;
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
  const U = {
    uTime: { value: 0 }, uSink: { value: 0 }, uWater: { value: 0 }, uDim: { value: 0 },
    uDrift: { value: new THREE.Vector2() }, uSwell: { value: 1 }, uLight: { value: 1 },
    uTwinkle: { value: 0.8 }, uDensity: { value: 1 }, uPatch: { value: 0.2 }, uSens: { value: 1 },
    uCount: { value: 0 }, uRes: { value: new THREE.Vector2(1, 1) }, uAspect: { value: 1 },
    uTanHalf: { value: Math.tan(THREE.MathUtils.degToRad(FOV / 2)) },
    uTrail: { value: Array.from({ length: TRAIL_SIZE }, () => new THREE.Vector4(0, 0, -100, 0)) },
    uTrailCount: { value: 0 },
    uPitch: { value: 0 }, uSurfH: { value: SURF_H0 }, uSurface: { value: 1 },
  };

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(FOV, 1, 0.1, 100);

  // Water background: one full-screen triangle.
  const bgGeo = new THREE.BufferGeometry();
  bgGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 3, -1, 0, -1, 3, 0]), 3));
  const bg = new THREE.Mesh(bgGeo, new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3, uniforms: U, vertexShader: BG_VERT, fragmentShader: BG_FRAG,
    depthTest: false, depthWrite: false, blending: THREE.NoBlending,
  }));
  bg.frustumCulled = false;
  bg.renderOrder = 0;
  scene.add(bg);

  // Plankton: instanced quads.
  const geo = new THREE.InstancedBufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]), 3));
  geo.setIndex([0, 1, 2, 0, 2, 3]);
  const data = makePoints();
  geo.setAttribute('aA', new THREE.InstancedBufferAttribute(data.a, 4));
  geo.setAttribute('aB', new THREE.InstancedBufferAttribute(data.b, 4));
  geo.setAttribute('aC', new THREE.InstancedBufferAttribute(data.c, 4));
  geo.instanceCount = 0;
  const plankton = new THREE.Mesh(geo, new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3, uniforms: U, vertexShader: PT_VERT, fragmentShader: PT_FRAG,
    transparent: true, depthTest: false, depthWrite: false,
    blending: THREE.CustomBlending, blendEquation: THREE.AddEquation,
    blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor,
  }));
  plankton.frustumCulled = false;
  plankton.renderOrder = 1;
  scene.add(plankton);

  // Sounding lead and its marked line, drawn after the plankton.
  const sounding = createSounding(THREE, { scene, overlay: oceanEl });

  // ---- State ----
  const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
  const dpr = window.devicePixelRatio || 1;
  const pixelSteps = [Math.min(dpr, 1.5), 1, 0.75].filter((p, i, arr) => i === 0 || p < arr[i - 1]);
  let pixelStep = 0;
  let cssW = 1, cssH = 1;
  let desired = 6000, target = 6000, ceiling = MAX_POINTS;
  let oceanTime = 0, sink = 0, water = 0, dim = 0, dimTarget = 0;
  let maxScroll = 0, anchors = [], first = true, live = false;
  let raf = 0, lastNow = 0, lastRender = 0, prevFull = false;
  let lastInput = performance.now();
  let easing = true, paused = false, stopped = false, lost = false;
  let trailIndex = 0, trailLast = -1e9, lastPx = null, lastPy = null, lastSampleAt = -1e9;
  let calib = [], lastCalib = 0, refresh = 0, winSum = 0, winCount = 0, skipFrames = 8, slowWindows = 0;
  const ratios = new Map();
  let firstRatios = true;
  const drift = U.uDrift.value;

  renderer.setPixelRatio(pixelSteps[0]);

  // ---- Sizing and anchors ----
  function resize() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    cssW = w; cssH = h;
    renderer.setSize(w, h, false);
    const buf = renderer.getDrawingBufferSize(new THREE.Vector2());
    U.uRes.value.copy(buf);
    U.uAspect.value = w / h;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    desired = Math.min(MAX_POINTS, Math.max(2500, Math.round(w * h * 0.011)));
    if (target > desired) target = desired;
  }

  function computeAnchors() {
    maxScroll = Math.max(0, document.documentElement.scrollHeight - window.innerHeight);
    anchors = [];
    document.querySelectorAll('[data-ocean]').forEach((el) => {
      const preset = PRESETS[el.dataset.ocean];
      if (!preset) return;
      const r = el.getBoundingClientRect();
      const centre = r.top + window.scrollY + r.height / 2 - window.innerHeight / 2;
      anchors.push({ y: Math.min(maxScroll, Math.max(0, centre)), preset });
    });
    // Each mark passes the lead when its section heading reaches 65% of the viewport height.
    const marks = [];
    for (const m of MARKS) {
      const sec = document.getElementById(m.id);
      const head = sec && sec.querySelector('h2');
      if (!head) continue;
      const reach = head.getBoundingClientRect().top + window.scrollY - window.innerHeight * 0.65;
      const frac = maxScroll > 0 ? Math.min(1, Math.max(0, reach / maxScroll)) : 0;
      marks.push({ fathom: m.fathom, label: head.textContent.trim(), sink: frac * SINK_TOTAL });
    }
    sounding.setMarks(marks);
  }

  const blend = {};
  function presetAt(y) {
    const n = anchors.length;
    if (!n) return PRESETS.hero;
    if (y <= anchors[0].y) return anchors[0].preset;
    if (y >= anchors[n - 1].y) return anchors[n - 1].preset;
    let i = 0;
    while (i < n - 2 && y >= anchors[i + 1].y) i++;
    const a = anchors[i], b = anchors[i + 1];
    if (b.y - a.y < 1) return b.preset;
    const t = smooth(a.y, b.y, y);
    for (const k of PRESET_KEYS) blend[k] = a.preset[k] + (b.preset[k] - a.preset[k]) * t;
    return blend;
  }

  // ---- Per-frame update ----
  function update(dt, jump) {
    const y = window.scrollY;
    const frac = maxScroll > 0 ? Math.min(1, Math.max(0, y / maxScroll)) : 0;
    const sinkT = frac * SINK_TOTAL;
    if (jump) {
      sink = sinkT; water = frac; dim = dimTarget;
    } else {
      sink += (sinkT - sink) * (1 - Math.exp(-dt / 0.2));
      water += (frac - water) * (1 - Math.exp(-dt / 0.3));
      dim += (dimTarget - dim) * (1 - Math.exp(-dt / 0.4));
    }
    easing = Math.abs(sinkT - sink) > 0.005 || Math.abs(frac - water) > 0.0005 || Math.abs(dimTarget - dim) > 0.004;
    const p = presetAt(y);
    U.uSink.value = sink; U.uWater.value = water; U.uDim.value = dim;
    const lift = smooth(0, PITCH_END, sink);
    U.uPitch.value = PITCH0 * (1 - lift);
    U.uSurfH.value = SURF_H0 + sink;
    U.uSurface.value = 1 - smooth(FADE_A, FADE_B, sink);
    U.uDensity.value = p.density; U.uTwinkle.value = p.twinkle; U.uSwell.value = p.swell;
    U.uLight.value = p.light; U.uPatch.value = p.patch; U.uSens.value = p.sens;
    if (jump) drift.set(p.curX * oceanTime, p.curY * oceanTime);
    else { drift.x += p.curX * dt; drift.y += p.curY * dt; }
    U.uTime.value = oceanTime;
    if (jump) U.uCount.value = target;
    else U.uCount.value += (target - U.uCount.value) * (1 - Math.exp(-dt / 0.35));
    geo.instanceCount = Math.ceil(U.uCount.value);
    U.uTrailCount.value = Math.min(trailIndex, TRAIL_SIZE);
    sounding.update({
      sink, water, dim, time: oceanTime, dt, jump, still: reduced.matches,
      width: cssW, height: cssH, aspect: U.uAspect.value, tanHalf: U.uTanHalf.value,
    });
  }

  function draw() {
    renderer.render(scene, camera);
    if (!live) { live = true; oceanEl.classList.add('is-live'); }
  }

  // ---- Adaptive point count ----
  // The refresh interval comes from empty frames before the first render (see tick), so it
  // reflects the display, not this scene. Two slow windows in a row cut the count; good windows
  // let the ceiling recover slowly, so a passing hitch does not lower the count for good.
  function adapt(interval) {
    if (skipFrames > 0) { skipFrames--; return; }
    winSum += interval; winCount++;
    if (winCount < 45) return;
    const mean = winSum / winCount;
    winSum = 0; winCount = 0;
    if (mean > refresh * 1.35) slowWindows++; else slowWindows = 0;
    if (slowWindows >= 2) {
      slowWindows = 0;
      ceiling = Math.max(1000, U.uCount.value * 0.9);
      target = Math.max(1000, target * 0.8);
      if (target <= 1500 && pixelStep < pixelSteps.length - 1) {
        pixelStep++;
        renderer.setPixelRatio(pixelSteps[pixelStep]);
        resize();
      }
    } else if (mean < refresh * 1.1) {
      ceiling = Math.min(desired, ceiling + (desired - ceiling) * 0.02);
      if (target < Math.min(desired, ceiling)) target = Math.min(desired, ceiling, target * 1.12);
    }
  }

  // ---- Loop ----
  function schedule() {
    if (!raf && !stopped && !paused && !lost && !reduced.matches && !document.hidden) raf = requestAnimationFrame(tick);
  }
  function wake() {
    lastInput = performance.now();
    if (!raf) { lastNow = 0; prevFull = false; schedule(); }
  }

  function tick(now) {
    raf = 0;
    if (!refresh) {
      if (lastCalib) calib.push(now - lastCalib);
      lastCalib = now;
      if (calib.length >= 16) {
        calib.sort((a, b) => a - b);
        refresh = calib[Math.floor(calib.length * 0.25)];
      }
      schedule();
      return;
    }
    const sinceInput = now - lastInput;
    const trailLive = oceanTime - lastSampleAt < TRAIL_LIFE;
    const full = sinceInput < 4000 || easing || trailLive;
    if (!full) {
      if (sinceInput > 90000) return; // idle: any input restarts the loop
      if (now - lastRender < 1000 / 24 - 2) { schedule(); return; }
    }
    const interval = lastNow ? now - lastNow : 0;
    const dt = lastNow ? Math.min(interval / 1000, 0.1) : 0;
    if (full && prevFull && interval > 0 && interval < 250) adapt(interval);
    else { winSum = 0; winCount = 0; }
    prevFull = full;
    lastNow = now; lastRender = now;
    oceanTime += dt;
    update(dt, first);
    first = false;
    draw();
    schedule();
  }

  // ---- Reduced motion: a still frame ----
  function still() {
    oceanTime = 30;
    U.uTrailCount.value = 0;
    target = Math.min(desired, 6000);
    update(0, true);
    draw();
  }
  let scrollTimer = 0;
  function onScrollStill() {
    clearTimeout(scrollTimer);
    scrollTimer = setTimeout(still, 200);
  }
  function applyMotionMode() {
    if (reduced.matches) {
      if (raf) { cancelAnimationFrame(raf); raf = 0; }
      trailIndex = 0;
      still();
    } else {
      wake();
    }
  }

  // ---- Pointer disturbance ----
  const IGNORE = '.slot, .cal-head, .sb-bar';
  function sample(x, y, target_, force) {
    if (reduced.matches || lost) return;
    if (target_ && target_.closest && target_.closest(IGNORE)) return;
    const now = performance.now();
    const moved = lastPx === null ? 99 : Math.hypot(x - lastPx, y - lastPy);
    if (!force && !(moved > 48 || (moved > 3 && now - trailLast > 50))) return;
    lastPx = x; lastPy = y; trailLast = now;
    const slot = trailIndex % TRAIL_SIZE;
    U.uTrail.value[slot].set((x / cssW) * 2 - 1, 1 - (y / cssH) * 2, oceanTime, sink);
    trailIndex++;
    lastSampleAt = oceanTime;
  }
  function onInput() { wake(); }
  const opt = { passive: true };
  window.addEventListener('pointermove', (e) => { sample(e.clientX, e.clientY, e.target, false); wake(); }, opt);
  window.addEventListener('pointerdown', (e) => { sample(e.clientX, e.clientY, e.target, true); wake(); }, opt);
  window.addEventListener('touchmove', (e) => {
    const t = e.touches[0];
    if (t) sample(t.clientX, t.clientY, e.target, false);
    wake();
  }, opt);
  window.addEventListener('wheel', onInput, opt);
  window.addEventListener('keydown', onInput, opt);
  window.addEventListener('touchstart', onInput, opt);
  window.addEventListener('scroll', () => { if (reduced.matches) onScrollStill(); else wake(); }, opt);

  // ---- Observers ----
  function onSize() {
    resize();
    computeAnchors();
    if (reduced.matches) still(); else wake();
  }
  new ResizeObserver(onSize).observe(canvas);
  new ResizeObserver(() => { computeAnchors(); if (reduced.matches) still(); else wake(); }).observe(document.body);
  window.addEventListener('resize', onSize, opt);

  // A mounted demo sets data-demo-state="running" on its slot. The ocean pauses while such a
  // slot is at least half visible, and dims while any slot is on screen.
  const slots = document.querySelectorAll('.slot[data-demo]');
  function updatePause() {
    let pause = false;
    slots.forEach((s) => {
      if (s.getAttribute('data-demo-state') === 'running' && (ratios.get(s) || 0) >= 0.5) pause = true;
    });
    if (pause && !paused) {
      paused = true;
      if (raf) { cancelAnimationFrame(raf); raf = 0; }
      if (!reduced.matches && !lost) { update(0, false); draw(); }
    } else if (!pause && paused) {
      paused = false;
      wake();
    }
  }
  if (slots.length) {
    const thresholds = Array.from({ length: 21 }, (_, i) => i * 0.05);
    const io = new IntersectionObserver((entries) => {
      for (const e of entries) ratios.set(e.target, e.intersectionRatio);
      let m = 0;
      ratios.forEach((r) => { if (r > m) m = r; });
      dimTarget = smooth(0.1, 0.8, m);
      if (firstRatios) { dim = dimTarget; firstRatios = false; }
      updatePause();
      if (reduced.matches) onScrollStill(); else wake();
    }, { threshold: thresholds });
    slots.forEach((s) => io.observe(s));
    const mo = new MutationObserver(updatePause);
    slots.forEach((s) => mo.observe(s, { attributes: true, attributeFilter: ['data-demo-state'] }));
  }

  document.addEventListener('visibilitychange', () => {
    if (document.hidden) { if (raf) { cancelAnimationFrame(raf); raf = 0; } }
    else wake();
  });
  reduced.addEventListener('change', applyMotionMode);
  canvas.addEventListener('webglcontextlost', (e) => {
    e.preventDefault();
    lost = true;
    if (raf) { cancelAnimationFrame(raf); raf = 0; }
    oceanEl.classList.remove('is-live');
    live = false;
  });

  // ---- Go ----
  resize();
  computeAnchors();
  target = Math.min(desired, 6000);
  if (reduced.matches) still();
  else schedule();
}

// ---- Point data ----
function makePoints() {
  let s = 0x0cea9a1;
  const rnd = () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const gauss = () => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd());
  const dn3 = NEAR ** 3, df3 = FAR ** 3;
  const depth = () => Math.cbrt(dn3 + (df3 - dn3) * rnd());
  const clusters = Array.from({ length: 14 }, () => ({ u: rnd() * 2 - 1, v: rnd() * 2 - 1, d: depth() }));
  const a = new Float32Array(MAX_POINTS * 4), b = new Float32Array(MAX_POINTS * 4), c = new Float32Array(MAX_POINTS * 4);
  for (let i = 0; i < MAX_POINTS; i++) {
    const roll = rnd();
    let kind = 0, u, v, d;
    if (roll < 0.08) kind = 2; else if (roll < 0.53) kind = 1;
    if (kind === 1) {
      const k = clusters[Math.floor(rnd() * clusters.length)];
      u = k.u + gauss() * 0.12;
      v = k.v + gauss() * 0.08;
      d = Math.min(FAR, Math.max(NEAR, k.d + gauss() * 1.5));
    } else {
      u = rnd() * 2 - 1; v = rnd() * 2 - 1; d = depth();
    }
    a.set([u, v, d, rnd()], i * 4);
    b.set([rnd(), rnd(), 0.6 + 0.8 * rnd(), 0.3 + 0.7 * rnd()], i * 4);
    const period = 20 + 20 * rnd();
    c.set([(2 * Math.PI) / period, rnd() * 2 * Math.PI, rnd(), kind], i * 4);
  }
  return { a, b, c };
}

// ---- Shaders ----
const BG_VERT = /* glsl */`
out vec2 vUv;
void main() {
  vUv = position.xy * 0.5 + 0.5;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}`;

const BG_FRAG = /* glsl */`
in vec2 vUv;
layout(location = 0) out highp vec4 fragColor;
uniform float uTime, uSink, uWater, uDim, uLight, uAspect, uTanHalf, uPitch, uSurfH, uSurface;

float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}
float vnoise(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash21(i), hash21(i + vec2(1, 0)), f.x), mix(hash21(i + vec2(0, 1)), hash21(i + vec2(1, 1)), f.x), f.y);
}
float fbm(vec2 p) {
  float v = 0.0, a = 0.5;
  for (int i = 0; i < 3; i++) { v += a * vnoise(p); p = p * 2.03 + 11.7; a *= 0.5; }
  return v;
}
float noise1(float x) {
  float i = floor(x), f = fract(x);
  f = f * f * (3.0 - 2.0 * f);
  return mix(hash21(vec2(i, 3.1)), hash21(vec2(i + 1.0, 3.1)), f);
}
// Water color by descent z in [0, 1]: sunlit reef turquoise attenuated per channel by
// Beer-Lambert absorption (red first, then green, then blue), in linear light, settling into
// the page charcoal #12110f at the bottom.
vec3 toSrgb(vec3 c) {
  c = clamp(c, 0.0, 1.0);
  return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c));
}
vec3 waterLinear(float z) {
  vec3 top = vec3(0.0356, 0.5647, 0.6240);      // #35c6cf
  vec3 lin = top * exp(-vec3(8.0, 5.0, 4.0) * z);
  vec3 charcoal = vec3(0.0060, 0.0056, 0.0048); // #12110f
  return mix(lin, charcoal, smoothstep(0.7, 1.0, z));
}
// Height-field slope of the sea surface: four slow sine waves (periods 7 to 14 s), analytic derivative.
vec2 seaSlope(vec2 p, float t) {
  vec2 d = vec2(0.0);
  d += vec2(0.894, 0.447) * 0.040 * cos(dot(vec2(0.894, 0.447), p) * 1.1 + t * 0.90);
  d += vec2(-0.6, 0.8) * 0.034 * cos(dot(vec2(-0.6, 0.8), p) * 1.7 + t * 0.66 + 1.3);
  d += vec2(0.316, -0.949) * 0.040 * cos(dot(vec2(0.316, -0.949), p) * 0.8 + t * 0.52 + 2.6);
  d += vec2(-0.949, -0.316) * 0.022 * cos(dot(vec2(-0.949, -0.316), p) * 2.3 + t * 0.45 + 4.1);
  return d;
}
void main() {
  // The page starts several meters down (0.14 of the curve), below the bright shallows. The span
  // shown on one screen narrows with depth, so the bottom settles fully into the charcoal.
  float span = mix(0.26, 0.12, uWater);
  float depth = 0.14 + uWater * (0.86 - span) + (1.0 - vUv.y) * span;
  vec3 col = toSrgb(waterLinear(depth));

  // Slow water variation, shifted a little with the descent.
  vec2 q = vec2(vUv.x * uAspect, vUv.y) * 1.6 + vec2(uTime * 0.008, uSink * 0.03);
  col *= 1.0 + 0.07 * (fbm(q) - 0.5);

  // The sea surface seen from below: one plane above the camera, a rippled normal, no reflections.
  // Inside the critical angle (48.6 degrees) it transmits sky light, Snell's window; beyond it the
  // surface reflects the dark water, so only a faint tone remains.
  if (uSurface > 0.0) {
    vec2 ndc = vUv * 2.0 - 1.0;
    vec3 r = normalize(vec3(ndc.x * uAspect * uTanHalf, ndc.y * uTanHalf, -1.0));
    float cp = cos(uPitch), sp = sin(uPitch);
    vec3 dir = vec3(r.x, r.y * cp - r.z * sp, r.y * sp + r.z * cp);
    if (dir.y > 0.02) {
      float t = uSurfH / dir.y;
      vec2 sl = seaSlope(dir.xz * t, uTime);
      vec3 n = normalize(vec3(-sl.x, 1.0, -sl.y));
      float c = dot(dir, n);
      float inside = smoothstep(0.6614 - 0.025, 0.6614 + 0.025, c);
      float window = inside * (0.45 + 0.55 * smoothstep(0.6614, 1.0, c));
      float glow = mix(0.03, 1.0, window) * exp(-t * 0.24);
      vec3 reef = toSrgb(waterLinear(0.0));
      col += reef * glow * 0.8 * uSurface;
    }
  }

  // Light shafts from the surface, slanting down from the upper left, hero only.
  if (uLight > 0.0) {
    vec2 p = vec2((vUv.x - 0.5) * uAspect, vUv.y);
    vec2 o = vec2(-0.12 * uAspect + 0.04 * sin(uTime * 0.03), 1.3);
    vec2 v = p - o;
    float ang = atan(v.x, -v.y);
    float len = length(v);
    float n = 0.6 * noise1(ang * 9.0 + uTime * 0.02) + 0.4 * noise1(ang * 23.0 - uTime * 0.03 + 20.0);
    float shaft = smoothstep(0.42, 0.85, n);
    float cone = smoothstep(0.75, 0.1, abs(ang - 0.2));
    float fall = exp(-max(len - 0.5, 0.0) * 1.9);
    col += vec3(0.70, 1.0, 0.96) * shaft * cone * fall * 0.05 * uLight;
    col += vec3(0.45, 0.95, 0.92) * exp(-(1.0 - vUv.y) * 4.5) * 0.05 * uLight;
  }

  col *= mix(1.0, 0.55, uDim);
  col += (hash21(gl_FragCoord.xy) - 0.5) * (2.0 / 255.0);
  fragColor = vec4(col, 1.0);
}`;

const PT_VERT = /* glsl */`
in vec4 aA; // u, v, distance, rank
in vec4 aB; // wobble phase a, wobble phase b, size jitter, flare sensitivity
in vec4 aC; // twinkle rate, twinkle phase, brightness random, kind
uniform float uTime, uSink, uWater, uSwell, uTwinkle, uDensity, uPatch, uSens, uDim, uCount, uAspect, uTanHalf;
uniform vec2 uRes, uDrift;
uniform vec4 uTrail[${TRAIL_SIZE}];
uniform int uTrailCount;
out vec2 vUv;
out vec3 vCol;
out float vSharp;
out float vGlow;

float h31(vec3 p) {
  p = fract(p * vec3(0.1031, 0.1030, 0.0973));
  p += dot(p, p.yzx + 33.33);
  return fract((p.x + p.y) * p.z);
}
float vnoise3(vec3 p) {
  vec3 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(mix(h31(i), h31(i + vec3(1, 0, 0)), f.x), mix(h31(i + vec3(0, 1, 0)), h31(i + vec3(1, 1, 0)), f.x), f.y),
    mix(mix(h31(i + vec3(0, 0, 1)), h31(i + vec3(1, 0, 1)), f.x), mix(h31(i + vec3(0, 1, 1)), h31(i + vec3(1, 1, 1)), f.x), f.y),
    f.z);
}

void main() {
  vUv = position.xy;
  vCol = vec3(0.0);
  vSharp = 1.0;
  vGlow = 0.0;
  gl_Position = vec4(2.0, 2.0, 2.0, 1.0);

  float d = aA.z;
  float kind = aC.w;
  float thr = (kind > 0.5 && kind < 1.5) ? uDensity : uDensity * (1.0 - 0.85 * uPatch);
  float vis = 1.0 - smoothstep(thr - 0.08, thr, aA.w);
  float alpha = vis * clamp((uCount - float(gl_InstanceID)) / 300.0, 0.0, 1.0) * smoothstep(${NEAR.toFixed(1)}, ${(NEAR + 0.8).toFixed(1)}, d);
  if (alpha < 0.003) return;

  float t = uTime;
  float halfH = d * uTanHalf;
  float halfW = halfH * uAspect;

  // Slow wobble, shared swell, snow sinking.
  vec2 f = 0.1 + 0.2 * vec2(fract(aB.x * 7.31), fract(aB.y * 5.17));
  vec2 wob = 0.04 * vec2(sin(6.2832 * (f.x * t + aB.x)), sin(6.2832 * (f.y * t + aB.y) + 1.3));
  float x0 = aA.x * halfW * 1.25 + uDrift.x + wob.x;
  float swell = uSwell * 0.06 * sin(t * 0.25 + x0 * 0.3);
  float snow = kind > 1.5 ? -t * 0.04 : 0.0;
  float y0 = aA.y * halfH * 1.25 + uSink + uDrift.y + swell + wob.y + snow;
  float px = 2.5 * halfW, py = 2.5 * halfH;
  float x = mod(x0 + px * 0.5, px) - px * 0.5;
  float y = mod(y0 + py * 0.5, py) - py * 0.5;
  vec2 ndc = vec2(x / halfW, y / halfH);

  // Disturbance trail.
  float flare = 0.0;
  for (int i = 0; i < ${TRAIL_SIZE}; i++) {
    if (i >= uTrailCount) break;
    vec4 s = uTrail[i];
    float age = t - s.z;
    if (age < 0.0 || age > 1.6) continue;
    vec2 p = vec2(x / halfW, (y - (uSink - s.w)) / halfH);
    vec2 dd = (p - s.xy) * vec2(uAspect, 1.0);
    float r = 0.08 + 0.1 * age;
    float st = exp(-dot(dd, dd) / (r * r)) * exp(-age / 0.45) * smoothstep(0.0, 0.08, age);
    flare = max(flare, st);
  }
  float depthW = smoothstep(5.0, 7.5, d) * (1.0 - 0.45 * smoothstep(12.0, 18.0, d));
  flare = min(1.0, flare * aB.w * uSens * depthW * 1.8);

  // Size and depth of field.
  float focal = uRes.y * 0.5 / uTanHalf;
  float core = 0.016 * aB.z * (1.0 + 0.6 * flare);
  float corePx = core * focal / d;
  float coc = abs(1.0 / d - 1.0 / 9.0) * 20.0 * (uRes.y / 900.0) * (d > 9.0 ? 0.35 : 1.0);
  float rad = max(sqrt(corePx * corePx + coc * coc) + 1.0, 1.5);
  float cp = max(corePx, 0.7);
  float energy = min(1.0, (cp * cp) / (rad * rad));
  vSharp = clamp(corePx / rad, 0.0, 1.0);

  // Intensity and colour. Out-of-focus discs stay faint; flares and flashes belong to sharp points.
  float sharpW = smoothstep(0.15, 0.6, vSharp);
  float br = aC.z;
  float base = 0.1 + 1.6 * br * br * br * br;
  float tw = step(0.6, fract(br * 13.7)) * pow(max(0.0, sin(t * aC.x + aC.y)), 60.0) * uTwinkle;
  float absorb = exp(-d * 0.1);
  // Large slow patches where the plankton glows brighter, fixed to the water so they rise with the descent.
  float bloom = smoothstep(0.3, 0.75, vnoise3(vec3(x * 0.22, (y - uSink) * 0.22, d * 0.3 + t * 0.015)));
  float rest = base * energy * absorb * mix(0.4, 1.0, sharpW) * (1.0 + 3.0 * tw * mix(0.3, 1.0, sharpW)) * (0.55 + 0.9 * bloom) * 2.1;
  float fl = flare * mix(0.25, 1.0, sharpW);
  float glow = fl * (0.9 + 1.6 * br) * min(1.0, energy * 2.2) * pow(absorb, 0.35) * 2.0;
  vGlow = fl;
  float dark = smoothstep(0.06, 0.4, uWater);
  float inten = (rest * (0.25 + 0.75 * dark) + glow * (0.55 + 0.45 * dark)) * mix(1.0, 0.65, uDim);
  float h = fract(br * 37.0) - 0.5;
  vec3 col = vec3(0.173, 0.624, 0.592) + h * vec3(-0.04, 0.05, 0.07);
  col = mix(col, vec3(0.376, 0.965, 0.925), clamp(fl + tw * 0.8, 0.0, 1.0));
  if (kind > 1.5) { col = vec3(0.757, 0.729, 0.667); inten *= 0.2; }
  vCol = col * inten * alpha;

  vec2 ndcP = ndc + position.xy * rad * 2.0 / uRes;
  gl_Position = vec4(ndcP, 0.0, 1.0);
}`;

const PT_FRAG = /* glsl */`
layout(location = 0) out highp vec4 fragColor;
in vec2 vUv;
in vec3 vCol;
in float vSharp;
in float vGlow;
void main() {
  float r = length(vUv);
  if (r > 1.0) discard;
  float soft = smoothstep(1.0, 0.25, r);
  float sig = max(vSharp, 0.12) * 0.5;
  float g = exp(-r * r / (2.0 * sig * sig)) + (0.08 + 0.3 * vGlow) * exp(-r * r * 4.0);
  g *= smoothstep(1.0, 0.75, r);
  float k = smoothstep(0.35, 0.8, vSharp);
  float profile = mix(soft, g, k);
  fragColor = vec4(vCol * profile, 1.0);
}`;

if (canvas && oceanEl) start();
