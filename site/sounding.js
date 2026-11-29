// Sounding lead: a bronze hand lead and its marked line, descending with the visitor.
// ocean.js calls setMarks() when the layout changes and update() before every rendered frame.
// The marks are fixed in the water. The lead travels down past them, so the line seems to pay out:
// a mark emerges at the lead's eye when the visitor reaches its section, then rises up the line.

const DIST = 6;            // view distance of the lead in world units
const FRAC_X = 0.91;       // lead position as a fraction of the width
const FRAC_Y = 0.72;       // and of the height
const LINE_PX = 1.25;      // line width in CSS pixels
const TICK_PX = 10;        // tick length in CSS pixels
const FADE_TIME = 0.3;     // seconds to fade out of the way of content
const PAD = 10;            // clearance around content in CSS pixels
const LABEL_GAP = 12;      // gap between the line and a label

const RECT_VERT = /* glsl */`
in vec2 aPx;     // local position in CSS pixels
in vec2 aHalf;   // half size of the shape in CSS pixels
in float aAlpha;
out vec2 vPx;
out vec2 vHalf;
out float vAlpha;
out float vNdcY;
void main() {
  vPx = aPx; vHalf = aHalf; vAlpha = aAlpha;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  vNdcY = gl_Position.y / gl_Position.w;
}`;

const RECT_FRAG = /* glsl */`
precision highp float;
in vec2 vPx;
in vec2 vHalf;
in float vAlpha;
in float vNdcY;
layout(location = 0) out highp vec4 fragColor;
uniform vec3 uColor;
uniform float uFade, uWater, uFog;
${waterGlsl()}
void main() {
  vec2 q = abs(vPx) - vHalf;
  float d = max(q.x, q.y);
  float px = max(max(fwidth(vPx.x), fwidth(vPx.y)), 1e-4);
  float a = clamp(0.5 - d / px, 0.0, 1.0);
  vec3 col = mix(uColor, waterAt(uWater, vNdcY), uFog);
  fragColor = vec4(col, a * vAlpha * uFade);
}`;

const LEAD_VERT = /* glsl */`
out vec3 vN;
out float vNdcY;
void main() {
  vN = normalize(normalMatrix * normal);
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  vNdcY = gl_Position.y / gl_Position.w;
}`;

// Soft light from above (the surface), a little ambient, a faint rim, then fog toward the water.
const LEAD_FRAG = /* glsl */`
precision highp float;
in vec3 vN;
in float vNdcY;
layout(location = 0) out highp vec4 fragColor;
uniform vec3 uColor;
uniform float uFade, uWater, uFog;
${waterGlsl()}
void main() {
  vec3 n = normalize(vN);
  vec3 l = normalize(vec3(-0.25, 1.0, 0.45));
  float diff = dot(n, l) * 0.5 + 0.5;
  float rim = pow(1.0 - clamp(n.z, 0.0, 1.0), 3.0);
  vec3 col = uColor * (0.22 + 0.62 * diff * diff) + vec3(0.30, 0.42, 0.40) * rim * 0.10;
  vec3 water = waterAt(uWater, vNdcY);
  col = mix(col, water, uFog);
  fragColor = vec4(col, uFade);
}`;

// The water color at a screen height, with the same curve and depth mapping as ocean.js.
function waterGlsl() {
  return /* glsl */`
vec3 toSrgb(vec3 c) {
  c = clamp(c, 0.0, 1.0);
  return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c));
}
vec3 waterLinear(float z) {
  vec3 top = vec3(0.0356, 0.5647, 0.6240);
  vec3 lin = top * exp(-vec3(8.0, 5.0, 4.0) * z);
  vec3 charcoal = vec3(0.0060, 0.0056, 0.0048);
  return mix(lin, charcoal, smoothstep(0.7, 1.0, z));
}
vec3 waterAt(float water, float ndcY) {
  float span = mix(0.26, 0.12, water);
  float depth = 0.14 + water * (0.86 - span) + (1.0 - (ndcY * 0.5 + 0.5)) * span;
  return toSrgb(waterLinear(depth));
}`;
}

export function createSounding(THREE, { scene, overlay }) {
  const sm = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
  const U = { uWater: { value: 0 }, uFade: { value: 1 } };
  // Raw sRGB values: the shaders write straight to the sRGB canvas, as ocean.js does.
  const srgb = (hex) => new THREE.Vector3((hex >> 16 & 255) / 255, (hex >> 8 & 255) / 255, (hex & 255) / 255);

  // ---- Lead: a lathe body with a hollow cup in its base, and a small torus eye ----
  const leadMat = new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3, vertexShader: LEAD_VERT, fragmentShader: LEAD_FRAG,
    uniforms: { ...U, uColor: { value: srgb(0xb38b59) }, uFog: { value: 0.22 } },
    transparent: true, depthTest: false, depthWrite: false,
  });
  // Profile from the cup floor, down the cup wall, out along the rim, up the tapered outside.
  const profile = [
    [0.0, -0.088], [0.030, -0.090], [0.044, -0.098], [0.050, -0.150], [0.060, -0.152],
    [0.074, -0.146], [0.080, -0.125], [0.076, -0.07], [0.064, 0.0], [0.050, 0.08], [0.038, 0.135],
    [0.032, 0.152], [0.022, 0.166], [0.0, 0.172],
  ].map(([r, y]) => new THREE.Vector2(r, y));
  const body = new THREE.Mesh(new THREE.LatheGeometry(profile, 28), leadMat);
  const eye = new THREE.Mesh(new THREE.TorusGeometry(0.026, 0.0075, 8, 24), leadMat);
  eye.position.y = 0.172 + 0.02;
  // The pivot sits at the top of the eye, where the line is tied.
  const EYE_TOP = 0.172 + 0.02 + 0.026 + 0.0075;
  const lead = new THREE.Group();
  body.position.y = -EYE_TOP; eye.position.y -= EYE_TOP;
  lead.add(body, eye);
  lead.position.z = -DIST;
  body.renderOrder = eye.renderOrder = 2;
  scene.add(lead);

  // ---- Line and ticks: antialiased rectangles ----
  const rectMat = new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3, vertexShader: RECT_VERT, fragmentShader: RECT_FRAG,
    uniforms: { ...U, uColor: { value: srgb(0xc1baaa) }, uFog: { value: 0.3 } },
    transparent: true, depthTest: false, depthWrite: false,
  });
  const MAX_TICKS = 8;
  const QUADS = 1 + MAX_TICKS;
  const pos = new Float32Array(QUADS * 4 * 3), px = new Float32Array(QUADS * 4 * 2);
  const half = new Float32Array(QUADS * 4 * 2), alpha = new Float32Array(QUADS * 4);
  const idx = [];
  for (let q = 0; q < QUADS; q++) { const o = q * 4; idx.push(o, o + 1, o + 2, o, o + 2, o + 3); }
  const geo = new THREE.BufferGeometry();
  const attrs = {
    position: new THREE.BufferAttribute(pos, 3), aPx: new THREE.BufferAttribute(px, 2),
    aHalf: new THREE.BufferAttribute(half, 2), aAlpha: new THREE.BufferAttribute(alpha, 1),
  };
  for (const k in attrs) { attrs[k].setUsage(THREE.DynamicDrawUsage); geo.setAttribute(k, attrs[k]); }
  geo.setIndex(idx);
  const strips = new THREE.Mesh(geo, rectMat);
  strips.frustumCulled = false;
  strips.renderOrder = 2;
  scene.add(strips);

  // Writes one quad: center (x, y) in world units, half size (hx, hy) in CSS pixels, plus a 1 px margin.
  function setQuad(q, x, y, hx, hy, a, unit) {
    const mx = hx + 1, my = hy + 1;
    const wx = mx * unit, wy = my * unit;
    const sx = [-1, 1, 1, -1], sy = [-1, -1, 1, 1];
    for (let i = 0; i < 4; i++) {
      const v = q * 4 + i;
      pos[v * 3] = x + sx[i] * wx; pos[v * 3 + 1] = y + sy[i] * wy; pos[v * 3 + 2] = -DIST;
      px[v * 2] = sx[i] * mx; px[v * 2 + 1] = sy[i] * my;
      half[v * 2] = hx; half[v * 2 + 1] = hy;
      alpha[v] = a;
    }
  }

  // ---- Labels ----
  let marks = [], labels = [], rects = [], fade = 1, started = false;

  function measure() {
    const sy = window.scrollY;
    rects = [];
    document.querySelectorAll('.hero .inner, .slot').forEach((el) => {
      const r = el.getBoundingClientRect();
      rects.push({ l: r.left, r: r.right, t: r.top + sy, b: r.bottom + sy });
    });
    for (const lb of labels) lb.w = lb.el.offsetWidth;
  }

  function setMarks(next) {
    marks = next.slice(0, MAX_TICKS);
    labels.forEach((lb) => lb.el.remove());
    labels = marks.map((m) => {
      const el = document.createElement('div');
      el.className = 'sounding-label';
      const num = document.createElement('b');
      num.textContent = String(m.fathom);
      el.append(num, document.createTextNode(m.label));
      overlay.appendChild(el);
      return { el, w: 120, shown: false };
    });
    measure();
  }
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(measure);
  window.addEventListener('load', measure);
  window.addEventListener('resize', measure, { passive: true });

  function hits(rect, x0, y0, x1, y1) {
    return x1 > rect.l - PAD && x0 < rect.r + PAD && y1 > rect.t - PAD && y0 < rect.b + PAD;
  }

  function update(s) {
    const { sink, water, dim, time, dt, jump, still, width, height, aspect, tanHalf } = s;
    const halfH = DIST * tanHalf, halfW = halfH * aspect;
    const unit = (2 * halfH) / height;                 // world units per CSS pixel
    const pxPerUnit = 1 / unit;
    U.uWater.value = water;

    // Keep the longest label on screen: the line moves left on a narrow canvas.
    let maxW = 0;
    for (const lb of labels) if (lb.w > maxW) maxW = lb.w;
    const fx = Math.min(FRAC_X, (width - 8 - LABEL_GAP - maxW) / width);
    const baseX = (2 * fx - 1) * halfW;
    const centerY = (1 - 2 * FRAC_Y) * halfH;
    const topY = halfH * 1.04;
    const eyeY = centerY + EYE_TOP;                    // the line is tied at the top of the eye
    const up = topY - eyeY;

    // Slow sway of a degree or two, none when motion is reduced.
    const a = still ? 0 : THREE.MathUtils.degToRad(0.9 * Math.sin(time * 0.58) + 0.3 * Math.sin(time * 0.97 + 1.3));
    const dx = still ? 0 : up * Math.sin(a);
    const eyeX = baseX + dx;
    lead.position.set(eyeX, eyeY, -DIST);
    lead.rotation.z = a;
    lead.scale.setScalar(1);

    // Line from the eye to the top of the screen, straight between the two ends.
    const lineHalf = LINE_PX / 2;
    const xAt = (y) => eyeX + (baseX - eyeX) * ((y - eyeY) / up);
    {
      const o = 0;
      const mx = lineHalf + 1, wx = mx * unit;
      const xs = [eyeX - wx, eyeX + wx, baseX + wx, baseX - wx];
      const ys = [eyeY, eyeY, topY, topY];
      const sx = [-1, 1, 1, -1];
      for (let i = 0; i < 4; i++) {
        const v = o + i;
        pos[v * 3] = xs[i]; pos[v * 3 + 1] = ys[i]; pos[v * 3 + 2] = -DIST;
        px[v * 2] = sx[i] * mx; px[v * 2 + 1] = 0;
        half[v * 2] = lineHalf; half[v * 2 + 1] = 1e4;
        alpha[v] = 0.5;
      }
    }

    // Marks: fixed in the water, rising past the lead as the visitor descends.
    const dimK = 1 - 0.55 * dim;
    const ex = (x) => ((x / halfW) * 0.5 + 0.5) * width;                  // world x to CSS px
    const ey = (y) => (0.5 - (y / halfH) * 0.5) * height;                 // world y to CSS px
    const sy = window.scrollY;
    const lineX = ex(eyeX);
    const items = [];
    for (let i = 0; i < MAX_TICKS; i++) {
      const m = marks[i];
      let al = 0, y = 0;
      if (m) {
        const delta = sink - m.sink;
        y = eyeY + delta;
        al = delta <= 0 || y > topY ? 0 : sm(0.04, 0.45, delta) * (1 - sm(0.7, 4.0, delta));
      }
      if (m && al > 0.003) {
        setQuad(1 + i, xAt(y), y, TICK_PX / 2 + 0.01, LINE_PX / 2, Math.min(1, al * 1.3 + 0.0) * 0.9, unit);
        // Tick shifted right so that it sits on the line's right side and crosses it.
        items.push({ i, al, y });
      } else {
        setQuad(1 + i, 0, 1e3, 0, 0, 0, unit);
      }
    }
    for (let i = marks.length; i < MAX_TICKS; i++) setQuad(1 + i, 0, 1e3, 0, 0, 0, unit);
    for (const k in attrs) attrs[k].needsUpdate = true;

    // Never cover content: test the lead, the line and the visible labels against the hero block and the slots.
    let clear = true;
    if (rects.length) {
      const lx0 = lineX - 0.1 * pxPerUnit, lx1 = lineX + 0.1 * pxPerUnit;
      const ly0 = ey(eyeY) + sy - 0.02 * pxPerUnit, ly1 = ey(eyeY - 0.4) + sy;
      const lnx0 = lineX - 2, lnx1 = lineX + 2, lny0 = sy - 10, lny1 = ey(eyeY) + sy;
      for (const r of rects) {
        if (hits(r, lx0, ly0, lx1, ly1) || hits(r, lnx0, lny0, lnx1, lny1)) { clear = false; break; }
        for (const it of items) {
          if (it.al < 0.05) continue;
          const lb = labels[it.i], yy = ey(it.y) + sy;
          if (hits(r, lineX + LABEL_GAP, yy - 8, lineX + LABEL_GAP + lb.w, yy + 8)) { clear = false; break; }
        }
        if (!clear) break;
      }
    }
    const goal = clear ? 1 : 0;
    if (jump || !started) { fade = goal; started = true; }
    else if (dt > 0) fade += Math.max(-dt / FADE_TIME, Math.min(dt / FADE_TIME, goal - fade));
    const vis = fade * dimK;
    U.uFade.value = vis;

    // Labels: placed with transforms only, faded like their ticks.
    const shown = new Set();
    for (const it of items) {
      const lb = labels[it.i];
      const x = lineX + LABEL_GAP, yy = ey(it.y);
      lb.el.style.transform = `translate3d(${x.toFixed(1)}px, ${(yy - 7).toFixed(1)}px, 0)`;
      lb.el.style.opacity = (Math.min(1, it.al * 1.2) * vis * 0.95).toFixed(3);
      lb.shown = true; shown.add(it.i);
    }
    for (let i = 0; i < labels.length; i++) {
      if (!shown.has(i) && labels[i].shown) { labels[i].el.style.opacity = '0'; labels[i].shown = false; }
    }
  }

  return { setMarks, update };
}
