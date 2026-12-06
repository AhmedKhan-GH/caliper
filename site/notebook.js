// Scroll-driven notebook section for Python Integration.
// Rises after #model; ordinary notebook code is already present in Cells 1, 2, and 4. Scroll
// inserts and types only the Caliper lines (with green diff marks) and the new widget cell
// (Cell 3), runs the live heatmap/x0 widgets, diffusers tqdm bar, and mid-run Pause beat, then
// hands off into Native Workspace (#attribution).
// The markup in index.html represents the final state for no-JS and reduced-motion viewers.

import { snapOffset, openTo } from './line-snap.js?v=202611302030';
import { createLoadingGate, fetchBlobWithProgress } from './loading-gate.js?v=202612031600';

const DATA_URL = 'assets/diffusion/';
const DATA_MODULE_URL = './unet-data.js?v=202612031600';
const INF_RATE = 4.81;
const TOTAL_STEPS = 50;
const PAUSE_STEP = 24;
const PARTS = ' ▏▎▍▌▋▊▉';
const JUMP = 0.2;

const clamp01 = (v) => Math.min(1, Math.max(0, v));
const ease = (v) => {
  const x = clamp01(v);
  return x * x * (3 - 2 * x);
};
const lerp = (a, b, k) => a + (b - a) * k;
const pad2 = (v) => String(v).padStart(2, '0');
const clock = (s) => `${pad2(Math.floor(Math.floor(s) / 60))}:${pad2(Math.floor(s) % 60)}`;

const fmt = (v) => {
  if (!Number.isFinite(v) || v === 0) return '0';
  const a = Math.abs(v);
  return a >= 1e5 || a < 1e-3
    ? v.toExponential(2).replace('e+', 'e')
    : Number(v.toPrecision(3)).toString();
};

function formatTqdm(desc, n, total, rate, elapsed, cols) {
  const left = `${desc ? `${desc}: ` : ''}${String(Math.round((n / total) * 100)).padStart(3)}%|`;
  const timing = n === 0 ? '00:00<?' : `${clock(elapsed)}<${clock((total - n) / rate)}`;
  const speed = n === 0 ? '?it/s' : `${rate.toFixed(2).padStart(5)}it/s`;
  const right = `| ${n}/${total} [${timing}, ${speed}]`;
  const width = Math.max(10, cols - left.length - right.length);
  const eighths = Math.floor((n / total) * width * 8);
  const full = Math.floor(eighths / 8);
  const bar = '█'.repeat(full) + (full < width ? PARTS[eighths % 8] + ' '.repeat(width - full - 1) : '');
  return [left, bar, right];
}

function mountNotebook(section) {
  const q = (sel) => section.querySelector(sel);
  const stage = q('.nb-stage');
  const panel = q('[data-nb-panel]') || q('.nb-panel') || stage;
  const head = q('[data-nb-head]');
  if (!stage || !panel) return;

  // The longest code line, in characters, read from the markup before any typing state is applied.
  // fitCode() shrinks the code font so that this line fits a narrow window instead of being cut off.
  const codeChars = Math.max(0, ...[...section.querySelectorAll('.nb-input .cl-t')]
    .map((e) => e.textContent.replace(/\s+$/, '').length));

  const kstate = q('[data-nb-kstate]');
  const kdot = q('[data-nb-kdot]');
  const viewport = q('[data-nb-viewport]');
  const track = q('[data-nb-track]');
  const thumb = q('[data-nb-thumb]');

  const out3 = q('[data-nb-out="3"]');
  const out4 = q('[data-nb-out="4"]');
  const out5 = q('[data-nb-out="5"]');
  const canvas3d = q('[data-nb-3d]');
  const wrap3d = q('[data-nb-3d-wrap]');
  const controls = q('[data-nb-controls]');
  const badge = q('[data-nb-badge]');
  const btnPause = q('[data-nb-btn="pause"]');
  const btnResume = q('[data-nb-btn="resume"]');
  const btnStep = q('[data-nb-btn="step"]');
  const cursor = q('[data-nb-cursor]');

  const tqdmEl = q('[data-nb-tqdm]');
  const probe = q('[data-nb-probe]');

  const dots = ['conv_in', 'us2', 'x0', 'latent_path'].map((id) => q(`[data-nb-dot="${id}"]`)).filter(Boolean);

  function createCanvasSlot(id, defaultSize) {
    const canvas = q(`canvas[data-nb-canvas="${id}"]`);
    const info = q(`[data-nb-info="${id}"]`);
    const ctx = canvas ? canvas.getContext('2d') : null;
    if (canvas && (canvas.width !== defaultSize || canvas.height !== defaultSize)) {
      canvas.width = defaultSize;
      canvas.height = defaultSize;
    }
    return { id, canvas, ctx, info, res: 0, imgData: null, defaultSize };
  }

  const slotConv = createCanvasSlot('conv_in', 64);
  const slotUs2 = createCanvasSlot('us2', 64);
  const slotX0 = createCanvasSlot('x0', 128);
  const heatmapSlots = [slotConv, slotUs2];
  const allSlots = [slotConv, slotUs2, slotX0];

  // Measure only the added Caliper lines (.cl.cl-new) and optional anchor cursors per cell.
  // Ordinary rows (:not(.cl-new)) stay permanently visible from p = 0 to p = 1.
  function buildRowSchedule(newRows, startP, endP, { firstRowPreOpened = false, openWeight = 8, fixedOpenSpan = null } = {}) {
    if (!newRows.length) return;
    const span = Math.max(0.0001, endP - startP);
    if (newRows.length === 1 && fixedOpenSpan !== null && !firstRowPreOpened) {
      const r = newRows[0];
      r.openStart = startP;
      r.typeStart = Math.min(endP, startP + fixedOpenSpan);
      r.typeEnd = endP;
      return;
    }
    let totalW = 0;
    const weights = newRows.map((r, idx) => {
      const oW = idx === 0 && firstRowPreOpened ? 0 : openWeight;
      const tW = r.typeWeight;
      totalW += oW + tW;
      return { oW, tW };
    });
    const denom = Math.max(1, totalW);
    let acc = 0;
    for (let i = 0; i < newRows.length; i += 1) {
      const r = newRows[i];
      const { oW, tW } = weights[i];
      r.openStart = startP + (acc / denom) * span;
      acc += oW;
      r.typeStart = startP + (acc / denom) * span;
      acc += tW;
      r.typeEnd = i === newRows.length - 1 ? endP : startP + (acc / denom) * span;
    }
  }

  // Reversible scroll-threshold transition gate (fast-to-slow ease-out cubic).
  const easeOut = (t) => 1 - Math.pow(1 - t, 3);
  function makeGate(durSec, onUpdate) {
    let active = null;
    let val = 0;
    let from = 0;
    let to = 0;
    let elapsed = 0;
    let last = 0;
    let rafId = 0;
    function tick(now) {
      rafId = 0;
      const dt = Math.min(0.05, Math.max(0, (now - last) / 1000));
      last = now;
      elapsed += dt;
      const t = durSec > 0 ? Math.min(1, elapsed / durSec) : 1;
      val = from + (to - from) * easeOut(t);
      onUpdate(val);
      if (t < 1) rafId = requestAnimationFrame(tick);
    }
    return {
      get value() { return val; },
      set(next, instant = false) {
        const b = Boolean(next);
        const target = b ? 1 : 0;
        if (instant) {
          if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
          active = b;
          val = from = to = target;
          onUpdate(val);
          return;
        }
        if (active === b && to === target) return;
        active = b;
        from = val;
        to = target;
        elapsed = 0;
        last = performance.now();
        if (!rafId) rafId = requestAnimationFrame(tick);
      },
    };
  }

  let gateRedrawRaf = 0;
  const scheduleGateRender = () => {
    if (gateRedrawRaf || reduced) return;
    gateRedrawRaf = requestAnimationFrame(() => {
      gateRedrawRaf = 0;
      if (!reduced) renderState(driver.p);
    });
  };

  const cells = [1, 2, 3, 4, 5].map((index) => {
    const el = q(`[data-nb-cell="${index}"]`);
    const prompt = q(`[data-nb-prompt="${index}"]`);
    const code = q(`[data-nb-code="${index}"]`);
    const anchorRow = code
      ? (code.querySelector(`[data-nb-anchor="${index}"]`) || code.querySelector('[data-nb-anchor]'))
      : null;
    const anchorCur = anchorRow ? anchorRow.querySelector('.cur') : null;
    const newRows = code ? [...code.querySelectorAll('.cl.cl-new')].map((row) => {
      const ty = row.querySelector('.ty');
      const cur = row.querySelector('.cur-ty') || row.querySelector('.cur');
      const diff = row.querySelector('.cl-d i');
      const rawText = ty ? ty.textContent.replace(/\r?\n/g, '') : '';
      const len = rawText.length;
      const lead = rawText.match(/^ +/);
      const indent = lead ? Math.min(len, lead[0].length) : 0;
      const typeWeight = Math.max(4, len - indent);
      return {
        row,
        cur,
        diff,
        len,
        indent,
        typeWeight,
        openStart: 0,
        typeStart: 0,
        typeEnd: 0,
        openGate: makeGate(0.30, scheduleGateRender),
        lastOpen: null,
        lastDiff: null,
        lastChars: -1,
        lastCur: null,
      };
    }) : [];
    const isNewCell = Boolean(el && el.hasAttribute('data-nb-new-cell')) || index === 3 || index === 5;
    return {
      index,
      el,
      prompt,
      anchorCur,
      newRows,
      isNewCell,
      lastPrompt: null,
      lastActive: null,
      lastAnchorCur: null,
      lastRevealMode: '',
    };
  });

  // Precompute deterministic open/type intervals for each cell's .cl.cl-new rows.
  buildRowSchedule(cells[0].newRows, 0.012, 0.058, { fixedOpenSpan: 0.008 });
  buildRowSchedule(cells[1].newRows, 0.072, 0.114, { fixedOpenSpan: 0.008 });
  buildRowSchedule(cells[2].newRows, 0.130, 0.235, { firstRowPreOpened: true, openWeight: 6 });
  buildRowSchedule(cells[3].newRows, 0.245, 0.305, { firstRowPreOpened: false, openWeight: 7 });
  buildRowSchedule(cells[4].newRows, 0.670, 0.735, { firstRowPreOpened: true, openWeight: 6 });

  const cell3Gate = makeGate(0.38, scheduleGateRender);
  const out3Gate = makeGate(0.45, scheduleGateRender);
  const out4Gate = makeGate(0.32, scheduleGateRender);
  const pauseGate = makeGate(0.52, scheduleGateRender);
  const cell5Gate = makeGate(0.38, scheduleGateRender);
  const out5Gate = makeGate(0.45, scheduleGateRender);

  if (cursor) {
    cursor.style.left = '0px';
    cursor.style.top = '0px';
    cursor.style.pointerEvents = 'none';
  }

  for (const btn of [btnPause, btnResume, btnStep]) {
    if (btn) btn.disabled = false;
  }

  // Compact interactive 3D latent trajectory widget. The points are the top three principal components of the
  // 51 real U-Net input latents of the recorded run (latent-path.json). The view turns only with the scroll
  // progress of the section; a drag orbits it freely and the view stays there until the next scroll.
  function createLatentPath3D(canvas, wrap) {
    if (!canvas || !wrap) {
      return { setData() {}, setState() {}, resize() {}, stop() {} };
    }
    const ctx = canvas.getContext('2d');
    const DEFAULT_AZ = -0.5;
    const DEFAULT_EL = 0.34;
    const SWEEP = Math.PI * 3;  // azimuth turned by the scroll across the whole section
    const P_REST = 0.82;        // scroll progress at which the plate shows the default view
    const EL_LIMIT = 0.9;
    const T_FIRST = 981;
    const T_LAST = 1;
    // The box follows the extent of the data (all three axes share one scale), with a minimum half size so that a
    // thin axis stays visible.
    let ex = 1.08;
    let ey = 1.08;
    let ez = 1.08;
    let boxVerts = [];
    function setBox(points) {
      const m = [0, 0, 0];
      for (const pt of points) for (let k = 0; k < 3; k += 1) m[k] = Math.max(m[k], Math.abs(pt[k]));
      [ex, ey, ez] = m.map((v) => Math.max(0.24, v * 1.08));
      boxVerts = [
        [-ex, -ey, -ez], [ex, -ey, -ez], [ex, ey, -ez], [-ex, ey, -ez],
        [-ex, -ey, ez], [ex, -ey, ez], [ex, ey, ez], [-ex, ey, ez],
      ];
    }
    const BOX_EDGES = [
      [0, 1], [1, 2], [2, 3], [3, 0],
      [4, 5], [5, 6], [6, 7], [7, 4],
      [0, 4], [1, 5], [2, 6], [3, 7],
    ];

    let pts = [];
    let lut = null;
    let variance = null;
    let progress = 0;
    let dAz = 0;
    let dEl = 0;
    let down = null;
    let activeStep = PAUSE_STEP;
    let shown = false;
    let cssW = 0;
    let cssH = 0;
    let dpr = 1;

    setBox([]);

    function viridisHex(frac) {
      const idx = Math.max(0, Math.min(255, Math.round(clamp01(frac) * 255))) * 4;
      if (!lut) return '#2bb3b1';
      return `rgb(${lut[idx]}, ${lut[idx + 1]}, ${lut[idx + 2]})`;
    }

    const azNow = () => DEFAULT_AZ + (progress - P_REST) * SWEEP + dAz;
    const elNow = () => Math.max(-EL_LIMIT, Math.min(EL_LIMIT, DEFAULT_EL + dEl));

    function sizeCanvas() {
      const w = wrap.clientWidth;
      const h = wrap.clientHeight;
      if (!(w > 0 && h > 0)) return false;
      const nextDpr = Math.min(3, (window.devicePixelRatio || 1) * (canvas.currentCSSZoom || 1));
      const pw = Math.max(1, Math.round(w * nextDpr));
      const ph = Math.max(1, Math.round(h * nextDpr));
      if (canvas.width !== pw || canvas.height !== ph || cssW !== w || cssH !== h || dpr !== nextDpr) {
        canvas.width = pw;
        canvas.height = ph;
        cssW = w;
        cssH = h;
        dpr = nextDpr;
      }
      return true;
    }

    function draw() {
      if (!ctx || !sizeCanvas()) return;
      const w = cssW;
      const h = cssH;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.fillStyle = '#12110f';
      ctx.fillRect(0, 0, w, h);

      const camDist = 4.35;
      const az = azNow();
      const el = elNow();
      const ca = Math.cos(az);
      const sa = Math.sin(az);
      const ce = Math.cos(el);
      const se = Math.sin(el);

      // Scale and centre the view so that the box (which holds the whole path) fills the plate in every view.
      let x0 = Infinity; let x1 = -Infinity; let y0 = Infinity; let y1 = -Infinity;
      for (const [x, y, z] of boxVerts) {
        const rx = x * ca - z * sa;
        const rz0 = x * sa + z * ca;
        const ry = y * ce - rz0 * se;
        const rz = y * se + rz0 * ce;
        const f = 1 / Math.max(0.6, camDist - rz);
        x0 = Math.min(x0, rx * f); x1 = Math.max(x1, rx * f);
        y0 = Math.min(y0, ry * f); y1 = Math.max(y1, ry * f);
      }
      const PAD_X = 14;
      const PAD_TOP = 22; // clear of the hint text at the top left
      const PAD_BOTTOM = 12;
      const fovScale = Math.min((w - 2 * PAD_X) / (x1 - x0), (h - PAD_TOP - PAD_BOTTOM) / (y1 - y0));
      const cx = w * 0.5 - ((x0 + x1) * 0.5) * fovScale;
      const cy = (PAD_TOP + h - PAD_BOTTOM) * 0.5 + ((y0 + y1) * 0.5) * fovScale;

      const proj = (x, y, z) => {
        const rx = x * ca - z * sa;
        const rz0 = x * sa + z * ca;
        const ry = y * ce - rz0 * se;
        const rz = y * se + rz0 * ce;
        const f = fovScale / Math.max(0.6, camDist - rz);
        return { sx: cx + rx * f, sy: cy - ry * f, rz, f };
      };

      // Subtle atmospheric depth glow at center of cube.
      const rad = Math.min(w, h) * 0.52;
      const glow = ctx.createRadialGradient(cx, cy, 4, cx, cy, rad);
      glow.addColorStop(0, 'rgba(43, 179, 177, 0.065)');
      glow.addColorStop(1, 'rgba(18, 17, 15, 0)');
      ctx.fillStyle = glow;
      ctx.fillRect(0, 0, w, h);

      // 1. Subtle 3D bounding cube (depth-shaded edges).
      const cv = boxVerts.map(([x, y, z]) => proj(x, y, z));
      ctx.lineWidth = 1;
      for (let i = 0; i < BOX_EDGES.length; i += 1) {
        const a = cv[BOX_EDGES[i][0]];
        const b = cv[BOX_EDGES[i][1]];
        const midZ = (a.rz + b.rz) * 0.5;
        const front = midZ > 0;
        ctx.strokeStyle = front ? 'rgba(110, 106, 98, 0.42)' : 'rgba(65, 63, 58, 0.28)';
        ctx.beginPath();
        ctx.moveTo(a.sx, a.sy);
        ctx.lineTo(b.sx, b.sy);
        ctx.stroke();
      }

      // 2. Axes along the three edges that meet at one corner. Their labels are placed with the other labels below.
      const axOrigin = proj(-ex, -ey, -ez);
      const axEnds = [
        { label: 'PC1', pt: proj(ex, -ey, -ez), dir: proj(ex + 0.3, -ey, -ez) },
        { label: 'PC2', pt: proj(-ex, ey, -ez), dir: proj(-ex, ey + 0.3, -ez) },
        { label: 'PC3', pt: proj(-ex, -ey, ez), dir: proj(-ex, -ey, ez + 0.3) },
      ];
      ctx.strokeStyle = 'rgba(179, 139, 89, 0.22)';
      ctx.beginPath();
      ctx.moveTo(axOrigin.sx, axOrigin.sy);
      ctx.lineTo(cv[1].sx, cv[1].sy);
      ctx.moveTo(axOrigin.sx, axOrigin.sy);
      ctx.lineTo(cv[3].sx, cv[3].sy);
      ctx.moveTo(axOrigin.sx, axOrigin.sy);
      ctx.lineTo(cv[4].sx, cv[4].sy);
      ctx.stroke();

      if (!pts.length) return;

      const n = pts.length;
      const projected = new Array(n);
      const floorPts = new Array(n);
      let activeIdx = 0;
      let bestDist = Infinity;
      for (let i = 0; i < n; i += 1) {
        const [x, y, z, ev, infStep, ts] = pts[i];
        const frac = Number.isFinite(ts) ? clamp01((T_FIRST - ts) / (T_FIRST - T_LAST)) : i / Math.max(1, n - 1);
        projected[i] = { ...proj(x, y, z), i, ev, infStep, ts, frac };
        floorPts[i] = proj(x, -ey, z);
        const d = Math.abs(infStep - activeStep);
        if (d <= bestDist) { bestDist = d; activeIdx = i; }
      }

      // 3. Floor shadow projection of the trajectory for unmistakable 3D elevation cues.
      ctx.strokeStyle = 'rgba(143, 137, 124, 0.20)';
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      for (let i = 0; i < n; i += 1) {
        if (i === 0) ctx.moveTo(floorPts[i].sx, floorPts[i].sy);
        else ctx.lineTo(floorPts[i].sx, floorPts[i].sy);
      }
      ctx.stroke();

      // Drop line from the active step marker to the floor.
      const act = projected[activeIdx];
      const actFloor = floorPts[activeIdx];
      ctx.save();
      ctx.setLineDash([2, 3]);
      ctx.strokeStyle = 'rgba(179, 139, 89, 0.45)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(act.sx, act.sy);
      ctx.lineTo(actFloor.sx, actFloor.sy);
      ctx.stroke();
      ctx.restore();

      // 4. Connecting 3D polyline colored along Viridis.
      ctx.lineCap = 'round';
      ctx.lineWidth = 2.0;
      for (let i = 0; i < n - 1; i += 1) {
        const a = projected[i];
        const b = projected[i + 1];
        ctx.strokeStyle = viridisHex((a.frac + b.frac) * 0.5);
        ctx.beginPath();
        ctx.moveTo(a.sx, a.sy);
        ctx.lineTo(b.sx, b.sy);
        ctx.stroke();
      }

      // 5. Depth-sorted 3D trajectory points (back to front).
      const baseF = fovScale / camDist;
      const sorted = [...projected].sort((a, b) => a.rz - b.rz);
      for (let k = 0; k < sorted.length; k += 1) {
        const q = sorted[k];
        const isEnd = q.i === 0 || q.i === n - 1;
        const isAct = q.i === activeIdx;
        const scale = q.f / baseF;
        const r = Math.max(2.1, Math.min(5.0, (isEnd || isAct ? 3.8 : 2.7) * scale));
        ctx.fillStyle = viridisHex(q.frac);
        ctx.beginPath();
        ctx.arc(q.sx, q.sy, r, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = isAct ? '#b38b59' : 'rgba(18, 17, 15, 0.72)';
        ctx.lineWidth = isAct ? 1.8 : 0.9;
        ctx.stroke();
      }

      // 6. Bronze selection halo and label on the active step, plus subtle endpoint tags.
      ctx.strokeStyle = '#b38b59';
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.arc(act.sx, act.sy, 7.2, 0, Math.PI * 2);
      ctx.stroke();

      // Labels never overlap: each one tries positions around its anchor and takes the first that is free and
      // inside the plate. The step, noise and reef labels always draw. An axis label that finds no free place is dropped.
      ctx.font = '10px "Plex Mono", ui-monospace, Menlo, monospace';
      ctx.textBaseline = 'middle';
      ctx.textAlign = 'left';
      const taken = [];
      const hintText = variance ? `PCA of latents · ${variance} var · whitened` : 'PCA of latents · whitened';
      taken.push({ x: 6, y: 4, w: ctx.measureText(hintText).width + 8, h: 14 });
      const legend = wrap.querySelector('.nb-3d-legend');
      if (legend) {
        const lr = legend.getBoundingClientRect();
        const cr = canvas.getBoundingClientRect();
        taken.push({ x: lr.left - cr.left - 3, y: lr.top - cr.top - 3, w: lr.width + 6, h: lr.height + 6 });
      }
      // Points occupy space too: keep labels off the dots.
      const dotBoxes = projected.map((q) => ({ x: q.sx - 4, y: q.sy - 4, w: 8, h: 8 }));
      const GAP = 6; // least gap between two label boxes, in pixels
      const hit = (a, b, g = GAP) => a.x - g < b.x + b.w && b.x < a.x + a.w + g && a.y - g < b.y + b.h && b.y < a.y + a.h + g;
      const DIRS = [[1, 0], [-1, 0], [0, -1], [0, 1], [0.7, -0.7], [-0.7, -0.7], [0.7, 0.7], [-0.7, 0.7]];
      function place(text, ax, ay, color, essential, pref, avoidDots) {
        const tw = ctx.measureText(text).width;
        const th = 12;
        let best = null;
        for (const dist of [11, 19, 29, 41]) {
          const order = pref ? [pref, ...DIRS.filter((d) => d !== pref)] : DIRS;
          for (const [dx, dy] of order) {
            const px = ax + dx * dist;
            const py = ay + dy * dist;
            const rect = { x: dx > 0.3 ? px : (dx < -0.3 ? px - tw : px - tw / 2), y: py - th / 2, w: tw, h: th };
            if (rect.x < 3 || rect.y < 3 || rect.x + rect.w > w - 3 || rect.y + rect.h > h - 3) continue;
            let bad = taken.some((t) => hit(rect, t));
            if (!bad && avoidDots) bad = dotBoxes.some((t) => hit(rect, t, 2));
            if (!bad) { best = rect; break; }
          }
          if (best) break;
        }
        if (!best && essential) {
          // No free place: take the position with the least overlap with the other labels.
          let score = Infinity;
          for (const [dx, dy] of DIRS) {
            const px = ax + dx * 12;
            const py = ay + dy * 12;
            const rect = { x: Math.max(3, Math.min(w - 3 - tw, dx > 0.3 ? px : (dx < -0.3 ? px - tw : px - tw / 2))), y: Math.max(3, Math.min(h - 3 - th, py - th / 2)), w: tw, h: th };
            const sc = taken.filter((t) => hit(rect, t)).length;
            if (sc < score) { score = sc; best = rect; }
          }
        }
        if (!best) return;
        taken.push(best);
        ctx.fillStyle = color;
        ctx.textAlign = 'left';
        ctx.fillText(text, best.x, best.y + best.h / 2);
      }

      const prev = projected[Math.max(0, activeIdx - 2)];
      const next = projected[Math.min(n - 1, activeIdx + 2)];
      let nx = act.sx - (prev.sx + next.sx) * 0.5;
      let ny = act.sy - (prev.sy + next.sy) * 0.5;
      const nlen = Math.hypot(nx, ny);
      if (nlen > 0.5) { nx /= nlen; ny /= nlen; } else { nx = 0; ny = -1; }
      place(`step ${act.infStep}`, act.sx, act.sy, '#b38b59', true, [nx, ny], true);
      place('noise', projected[0].sx, projected[0].sy, '#c1baaa', true, null, true);
      place('reef', projected[n - 1].sx, projected[n - 1].sy, '#e8e0d0', true, null, true);
      ctx.font = '9.5px "Plex Mono", ui-monospace, Menlo, monospace';
      for (const ax of axEnds) {
        const dx = ax.dir.sx - ax.pt.sx;
        const dy = ax.dir.sy - ax.pt.sy;
        const len = Math.hypot(dx, dy) || 1;
        place(ax.label, ax.pt.sx, ax.pt.sy, '#7b766c', false, [dx / len, dy / len], true);
      }

      ctx.font = '10px "Plex Mono", ui-monospace, Menlo, monospace';
      ctx.fillStyle = 'rgba(143, 137, 124, 0.72)';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText(hintText, 10, 8);
    }

    canvas.addEventListener('pointerdown', (e) => {
      if (e.button !== 0) return;
      down = { x: e.clientX, y: e.clientY, dAz, dEl, id: e.pointerId, touch: e.pointerType !== 'mouse', moved: false };
      try { canvas.setPointerCapture(e.pointerId); } catch {}
    });
    canvas.addEventListener('pointermove', (e) => {
      if (!down || down.id !== e.pointerId) return;
      const dx = e.clientX - down.x;
      const dy = e.clientY - down.y;
      if (!down.moved && Math.hypot(dx, dy) > 3) {
        down.moved = true;
        canvas.classList.add('is-dragging');
      }
      if (down.moved) {
        dAz = down.dAz + dx * 0.011;
        if (!down.touch) dEl = Math.max(-EL_LIMIT - DEFAULT_EL, Math.min(EL_LIMIT - DEFAULT_EL, down.dEl + dy * 0.009));
        draw();
      }
    });
    const endDrag = (e) => {
      if (!down || down.id !== e.pointerId) return;
      down = null;
      canvas.classList.remove('is-dragging');
    };
    canvas.addEventListener('pointerup', endDrag);
    canvas.addEventListener('pointercancel', endDrag);
    canvas.addEventListener('dblclick', () => {
      dAz = 0;
      dEl = 0;
      draw();
    });

    return {
      setData(points, viridis, meta) {
        pts = Array.isArray(points) ? points : [];
        setBox(pts);
        lut = viridis || null;
        const v = meta && Array.isArray(meta.variance_explained) ? meta.variance_explained : null;
        variance = v && v.length >= 3 ? `${((v[0] + v[1] + v[2]) * 100).toFixed(1)}%` : null;
        draw();
      },
      setState({ active, step, progress: nextProgress }) {
        const nextShown = Boolean(active);
        const nextStep = Number.isFinite(step) && step > 0 ? step : PAUSE_STEP;
        const nextP = Number.isFinite(nextProgress) ? nextProgress : progress;
        const changed = nextShown !== shown || nextStep !== activeStep || Math.abs(nextP - progress) > 1e-6;
        shown = nextShown;
        activeStep = nextStep;
        progress = nextP;
        if (shown && changed) draw();
      },
      resize() {
        if (shown) draw();
      },
      stop() {},
    };
  }

  const latent3d = createLatentPath3D(canvas3d, wrap3d);
  const widgetsEl = q('.nb-widgets');
  const widgetsGate = widgetsEl ? createLoadingGate(widgetsEl, { total: 21, compact: true }) : null;
  const plot3dGate = wrap3d ? createLoadingGate(wrap3d, { total: 21, compact: true }) : null;

  // Recording data (loaded lazily when section approaches the viewport).
  let rec = null;
  let viridisRgba = null;
  let latentPathData = null;
  const stepToEval = new Map();

  function evalIndexForStep(infStep) {
    if (!rec) return infStep;
    const mapped = stepToEval.get(infStep);
    if (mapped !== undefined) return mapped;
    return Math.max(0, Math.min(rec.frameCount - 1, infStep));
  }

  function clearSlot(slot) {
    if (!slot.canvas || !slot.ctx) return;
    if (slot.canvas.width !== slot.defaultSize || slot.canvas.height !== slot.defaultSize) {
      slot.canvas.width = slot.defaultSize;
      slot.canvas.height = slot.defaultSize;
      slot.res = 0;
      slot.imgData = null;
    }
    slot.ctx.fillStyle = '#12110f';
    slot.ctx.fillRect(0, 0, slot.canvas.width, slot.canvas.height);
  }

  function drawHeatmap(slot, ei) {
    if (!slot.canvas || !slot.ctx || !rec || !viridisRgba) return;
    const d = rec.slabs.get(slot.id);
    if (!d) return;
    if (slot.res !== d.res || slot.canvas.width !== d.res || slot.canvas.height !== d.res || !slot.imgData) {
      slot.canvas.width = d.res;
      slot.canvas.height = d.res;
      slot.res = d.res;
      slot.imgData = slot.ctx.createImageData(d.res, d.res);
    }
    const [ox, oy] = rec.tileOrigin(slot.id, ei);
    const out = slot.imgData.data;
    const codes = d.codes;
    const atlasW = d.width;
    const res = d.res;
    for (let y = 0; y < res; y += 1) {
      const srcRow = (oy + y) * atlasW + ox;
      const dstRow = y * res * 4;
      for (let x = 0; x < res; x += 1) {
        const lutOff = codes[srcRow + x] * 4;
        const dstOff = dstRow + x * 4;
        out[dstOff] = viridisRgba[lutOff];
        out[dstOff + 1] = viridisRgba[lutOff + 1];
        out[dstOff + 2] = viridisRgba[lutOff + 2];
        out[dstOff + 3] = 255;
      }
    }
    slot.ctx.putImageData(slot.imgData, 0, 0);
    if (slot.info) {
      const [lo, hi] = rec.stepRange(slot.id, ei);
      slot.info.textContent = `${d.res}×${d.res}  [${fmt(lo)}, ${fmt(hi)}]`;
    }
  }

  function drawX0(ei) {
    if (!slotX0.canvas || !slotX0.ctx || !rec) return;
    if (slotX0.canvas.width !== 128 || slotX0.canvas.height !== 128) {
      slotX0.canvas.width = 128;
      slotX0.canvas.height = 128;
    }
    const [sx, sy, sw, sh] = rec.x0Tile(ei);
    slotX0.ctx.imageSmoothingEnabled = true;
    slotX0.ctx.imageSmoothingQuality = 'high';
    slotX0.ctx.drawImage(rec.x0, sx, sy, sw, sh, 0, 0, slotX0.canvas.width, slotX0.canvas.height);
    if (slotX0.info) slotX0.info.textContent = '512×512 RGBA';
  }

  let lastWidgetKey = '';
  function updateWidgets(infStep) {
    for (const dot of dots) {
      if (dot.dataset.state !== 'connected') dot.dataset.state = 'connected';
    }
    if (infStep <= 0) {
      if (lastWidgetKey === 'idle') return;
      lastWidgetKey = 'idle';
      for (const slot of allSlots) {
        clearSlot(slot);
        if (slot.info) slot.info.textContent = '-- × --';
      }
      return;
    }
    if (!rec) {
      if (lastWidgetKey === 'pending') return;
      lastWidgetKey = 'pending';
      for (const slot of allSlots) clearSlot(slot);
      if (slotConv.info) slotConv.info.textContent = '64×64  --';
      if (slotUs2.info) slotUs2.info.textContent = '64×64  --';
      if (slotX0.info) slotX0.info.textContent = '512×512 RGBA';
      return;
    }
    const ei = evalIndexForStep(infStep);
    const key = `rec:${ei}`;
    if (key === lastWidgetKey) return;
    lastWidgetKey = key;
    for (const slot of heatmapSlots) drawHeatmap(slot, ei);
    drawX0(ei);
  }

  // Added-line (.cl.cl-new) open, diff mark, typing, and cursor helpers with DOM write memoization.
  function setRowOpen(r, val) {
    const u = clamp01(val);
    const openStr = u >= 0.9995 ? '1' : u <= 0.0005 ? '0' : u.toFixed(4);
    if (r.lastOpen === openStr) return;
    r.lastOpen = openStr;
    r.row.style.setProperty('--open', openStr);
    // Explicitly bind height to calc(var(--lh) * var(--open, 1)) while opening/closed so
    // rows collapse cleanly even if a stylesheet rule sets .nb-input .cl { height: var(--lh); }.
    r.row.style.height = openStr === '1' ? '' : 'calc(var(--lh) * var(--open, 1))';
  }
  function setRowDiff(r, val) {
    if (!r.diff) return;
    const u = clamp01(val);
    const diffStr = u >= 0.9995 ? '1' : u <= 0.0005 ? '0' : u.toFixed(4);
    if (r.lastDiff === diffStr) return;
    r.lastDiff = diffStr;
    r.diff.style.opacity = diffStr;
  }
  function setRowChars(r, count) {
    if (r.lastChars === count) return;
    r.lastChars = count;
    r.row.style.setProperty('--chars', String(count));
  }
  function setRowCursor(r, on) {
    if (!r.cur || r.lastCur === on) return;
    r.lastCur = on;
    r.cur.style.opacity = on ? '1' : '0';
  }
  function setAnchorCursor(cell, on) {
    if (!cell.anchorCur || cell.lastAnchorCur === on) return;
    cell.lastAnchorCur = on;
    cell.anchorCur.style.opacity = on ? '1' : '0';
  }

  function setCellNewRowsState(cell, p, {
    anchorStart = -1,
    revealStart = -1,
    revealEnd = -1,
    showCursor = false,
    forceComplete = false,
  } = {}) {
    const rows = cell.newRows;
    if (!rows.length) {
      setAnchorCursor(cell, false);
      return;
    }

    if (forceComplete) {
      setAnchorCursor(cell, false);
      for (let i = 0; i < rows.length; i += 1) {
        const r = rows[i];
        setRowOpen(r, 1);
        setRowDiff(r, 1);
        setRowChars(r, r.len);
        setRowCursor(r, false);
      }
      return;
    }

    const first = rows[0];
    const last = rows[rows.length - 1];

    // New-cell reveal window (Cells 3 and 5): row 0 is already open (--open: 1) with its diff mark fading in,
    // cursor ready at column 0, and subsequent rows closed until typing reaches them.
    if (revealStart >= 0 && p >= revealStart && p < revealEnd) {
      const revealK = cell.index === 5 ? cell5Gate.value : cell3Gate.value;
      setAnchorCursor(cell, false);
      setRowOpen(first, 1);
      setRowDiff(first, revealK);
      setRowChars(first, first.indent);
      setRowCursor(first, showCursor);
      for (let i = 1; i < rows.length; i += 1) {
        const r = rows[i];
        setRowOpen(r, r.openGate.value);
        setRowDiff(r, clamp01(r.openGate.value * 1.3));
        setRowChars(r, 0);
        setRowCursor(r, false);
      }
      return;
    }

    // Before this cell's edit window starts.
    if (p < first.openStart) {
      const anchorOn = showCursor && anchorStart >= 0 && p >= anchorStart;
      setAnchorCursor(cell, anchorOn);
      for (let i = 0; i < rows.length; i += 1) {
        const r = rows[i];
        setRowOpen(r, r.openGate.value);
        setRowDiff(r, clamp01(r.openGate.value * 1.3));
        setRowChars(r, 0);
        setRowCursor(r, false);
      }
      return;
    }

    // After all added lines in this cell have finished typing.
    if (p >= last.typeEnd) {
      setAnchorCursor(cell, false);
      for (let i = 0; i < rows.length; i += 1) {
        const r = rows[i];
        setRowOpen(r, 1);
        setRowDiff(r, 1);
        setRowChars(r, r.len);
        setRowCursor(r, false);
      }
      return;
    }

    // Active opening and typing across the cell's .cl.cl-new rows.
    let anchorOn = false;
    let cursorRow = -1;

    for (let i = 0; i < rows.length; i += 1) {
      const r = rows[i];
      const openK = (i === 0 && revealStart >= 0) ? 1 : r.openGate.value;
      const diffK = clamp01(openK * 1.3);
      if (p < r.openStart) {
        setRowOpen(r, openK);
        setRowDiff(r, diffK);
        setRowChars(r, 0);
      } else if (p < r.typeStart) {
        setRowOpen(r, openK);
        setRowDiff(r, diffK);
        setRowChars(r, r.indent);
        if (i === 0 && anchorStart >= 0) {
          anchorOn = showCursor;
        } else if (i > 0) {
          cursorRow = i - 1;
        }
      } else if (p < r.typeEnd) {
        const u = clamp01((p - r.typeStart) / Math.max(0.0001, r.typeEnd - r.typeStart));
        const typed = r.len - r.indent;
        const chars = Math.min(r.len, Math.max(r.indent, r.indent + Math.round(u * typed)));
        setRowOpen(r, Math.max(openK, 1));
        setRowDiff(r, 1);
        setRowChars(r, chars);
        cursorRow = i;
      } else {
        setRowOpen(r, 1);
        setRowDiff(r, 1);
        setRowChars(r, r.len);
      }
    }

    setAnchorCursor(cell, anchorOn);
    for (let i = 0; i < rows.length; i += 1) {
      setRowCursor(rows[i], showCursor && !anchorOn && i === cursorRow);
    }
  }

  function updateCellReveal(cell, revealK, isReduced) {
    if (!cell || !cell.el) return;
    const el = cell.el;
    const k = isReduced ? 1 : revealK;
    if (k <= 0.001 && !isReduced) {
      if (cell.lastRevealMode === 'hidden') return;
      cell.lastRevealMode = 'hidden';
      el.style.display = 'none';
      el.style.opacity = '0';
      el.style.maxHeight = ''; el.style.visibility = '';
      el.style.marginBottom = '';
      el.style.overflow = '';
    } else if (k < 0.999 && !isReduced) {
      cell.lastRevealMode = 'reveal';
      const gap = track ? (parseFloat(getComputedStyle(track).rowGap) || 8) : 8;
      el.style.display = '';
      el.style.opacity = k.toFixed(4);
      el.style.maxHeight = ''; el.style.visibility = '';
      el.style.marginBottom = '';
      el.style.overflow = '';
      const fullH = el.offsetHeight;
      if (fullH > 0) {
        el.style.overflow = 'hidden';
        openTo(el, Math.ceil(fullH * k));
        el.style.marginBottom = `${(-gap * (1 - k)).toFixed(1)}px`;
      }
    } else {
      if (cell.lastRevealMode === 'shown') return;
      cell.lastRevealMode = 'shown';
      el.style.display = '';
      el.style.opacity = '';
      el.style.maxHeight = ''; el.style.visibility = '';
      el.style.marginBottom = '';
      el.style.overflow = '';
    }
  }

  function setCellMeta(cell, { promptText, active }) {
    if (cell.prompt && cell.lastPrompt !== promptText) {
      cell.lastPrompt = promptText;
      cell.prompt.textContent = promptText;
    }
    if (cell.el && cell.lastActive !== active) {
      cell.lastActive = active;
      cell.el.classList.toggle('is-active', active);
    }
  }

  // Terminal tqdm column measurement & write.
  let cols = 64;
  let colsMeasured = false;
  let lastTqdmKey = '';

  function measureCols() {
    if (!probe || !tqdmEl) return;
    const box = probe.parentElement || tqdmEl.parentElement || out4;
    if (!box) return;
    const cs = getComputedStyle(box);
    const padX = (parseFloat(cs.paddingLeft) || 0) + (parseFloat(cs.paddingRight) || 0);
    const width = box.clientWidth - padX;
    const ch = parseFloat(getComputedStyle(probe).width) / 1000;
    if (!(width > 0 && ch > 0)) return;
    colsMeasured = true;
    const next = Math.max(24, Math.floor(width / ch) - 1);
    if (next !== cols) {
      cols = next;
      lastTqdmKey = '';
    }
  }

  function writeTqdm(stepNum) {
    if (!tqdmEl) return;
    const key = `${stepNum}:${cols}`;
    if (key === lastTqdmKey) return;
    lastTqdmKey = key;
    const parts = formatTqdm('', stepNum, TOTAL_STEPS, INF_RATE, stepNum / INF_RATE, cols);
    if (tqdmEl.children.length >= 3) {
      for (let i = 0; i < 3; i += 1) tqdmEl.children[i].textContent = parts[i];
    } else {
      tqdmEl.textContent = parts.join('');
    }
  }

  // Controls & interactive override state.
  let manualActive = false;
  let manualPaused = null;
  let manualStep = null;
  let clickScrollY = 0;
  let resumeTimer = 0;
  let lastControlKey = '';
  let lastKernelKey = '';

  function stopResumeTimer() {
    if (resumeTimer) {
      clearInterval(resumeTimer);
      resumeTimer = 0;
    }
  }

  function clearManual() {
    stopResumeTimer();
    manualActive = false;
    manualPaused = null;
    manualStep = null;
  }

  function setBtn(btn, { disabled, pressed, paused }) {
    if (!btn) return;
    btn.disabled = false;
    btn.setAttribute('aria-disabled', disabled ? 'true' : 'false');
    btn.classList.toggle('is-disabled', Boolean(disabled));
    if (pressed !== undefined) btn.setAttribute('aria-pressed', pressed ? 'true' : 'false');
    if (paused !== undefined) btn.classList.toggle('is-paused', Boolean(paused));
  }

  function updateControls(runMode, infStep) {
    const key = `${runMode}:${infStep}`;
    if (key === lastControlKey) return;
    lastControlKey = key;

    if (badge) {
      badge.dataset.state = runMode;
      badge.textContent = runMode === 'paused' ? `paused at ${infStep}` : runMode;
    }
    if (runMode === 'idle') {
      setBtn(btnPause, { disabled: true, pressed: false, paused: false });
      setBtn(btnResume, { disabled: true });
      setBtn(btnStep, { disabled: true });
    } else if (runMode === 'running') {
      setBtn(btnPause, { disabled: false, pressed: false, paused: false });
      setBtn(btnResume, { disabled: true });
      setBtn(btnStep, { disabled: false });
    } else {
      setBtn(btnPause, { disabled: false, pressed: true, paused: true });
      setBtn(btnResume, { disabled: false });
      setBtn(btnStep, { disabled: infStep >= TOTAL_STEPS });
    }
  }

  function updateKernel(busy) {
    const key = busy ? '1' : '0';
    if (key === lastKernelKey) return;
    lastKernelKey = key;
    if (kstate) kstate.textContent = busy ? 'Busy' : 'Idle';
    if (kdot) kdot.classList.toggle('is-busy', busy);
  }

  // Scripted pointer cursor for Beat 4 (Pause click), driven by the crisp reversible pauseGate.
  let lastCursorKey = '';
  function updateCursor(pk, hide, fade = 1) {
    if (!cursor || !btnPause) return;
    if (hide || pk <= 0.001 || fade <= 0.001) {
      if (lastCursorKey !== 'off') {
        lastCursorKey = 'off';
        cursor.style.opacity = '0';
        btnPause.classList.remove('is-pressing');
      }
      return;
    }
    const parent = cursor.offsetParent || controls || out3;
    if (!parent) return;
    const pr = parent.getBoundingClientRect();
    const br = btnPause.getBoundingClientRect();
    if (!(pr.width > 0 && br.width > 0)) return;
    const scaleX = parent.offsetWidth > 0 ? pr.width / parent.offsetWidth : 1;
    const scaleY = parent.offsetHeight > 0 ? pr.height / parent.offsetHeight : 1;
    const targetX = (br.left - pr.left) / scaleX - parent.clientLeft + (br.width / scaleX) * 0.5;
    const targetY = (br.top - pr.top) / scaleY - parent.clientTop + (br.height / scaleY) * 0.5;

    let x = targetX;
    let y = targetY;
    let op = 1;
    let sc = 1;
    let pressing = false;

    if (pk < 0.55) {
      const u = clamp01(pk / 0.55);
      const k = easeOut(u);
      x = lerp(targetX + 54, targetX, k);
      y = lerp(targetY + 34, targetY, k);
      op = clamp01(u / 0.30);
    } else if (pk < 0.80) {
      const u = clamp01((pk - 0.55) / 0.25);
      const dip = Math.sin(u * Math.PI);
      x = targetX;
      y = targetY + dip * 1.5;
      sc = 1 - 0.12 * dip;
      pressing = true;
    } else {
      const u = clamp01((pk - 0.80) / 0.20);
      const k = easeOut(u);
      x = targetX + 6 * k;
      y = targetY + 8 * k;
      op = lerp(1, 0.85, k);
    }

    op *= clamp01(fade);
    const key = `${x.toFixed(1)}|${y.toFixed(1)}|${op.toFixed(3)}|${sc.toFixed(3)}|${pressing ? 1 : 0}`;
    if (key === lastCursorKey) return;
    lastCursorKey = key;
    cursor.style.opacity = op.toFixed(3);
    cursor.style.transform = `translate3d(${x.toFixed(1)}px, ${y.toFixed(1)}px, 0) scale(${sc.toFixed(3)})`;
    btnPause.classList.toggle('is-pressing', pressing);
  }

  // Auto-scroll inner notebook track so widgets + Cell 4 + tqdm fit inside viewport.
  let lastTrackKey = '';
  function computeMaxScroll() {
    if (!viewport || !track) return 0;
    const padBot = parseFloat(getComputedStyle(track).paddingBottom) || 0;
    const extra = Math.max(0, 10 - padBot);
    const contentBottom = track.offsetTop + track.scrollHeight + extra;
    return Math.max(0, contentBottom - viewport.clientHeight);
  }

  function cellTopRel(el) {
    if (!el || el.style.display === 'none') return 0;
    return el.offsetParent === track ? track.offsetTop + el.offsetTop : el.offsetTop;
  }

  function cellScrollNeed(el, vh, maxScroll) {
    if (!el || el.style.display === 'none') return 0;
    const top = cellTopRel(el);
    const bot = top + el.offsetHeight;
    const want = Math.min(Math.max(0, top - 8), Math.max(0, bot + 12 - vh));
    return Math.min(maxScroll, want);
  }

  function updateTrackScroll(p, isReduced) {
    if (!viewport || !track) return;
    const vh = viewport.clientHeight;
    if (!(vh > 0)) return;
    const maxScroll = computeMaxScroll();

    const need0 = cellScrollNeed(cells[0] && cells[0].el, vh, maxScroll);
    const need1 = cellScrollNeed(cells[1] && cells[1].el, vh, maxScroll);
    const need2 = cellScrollNeed(cells[2] && cells[2].el, vh, maxScroll);
    const need3 = cellScrollNeed(cells[3] && cells[3].el, vh, maxScroll);

    let scrollPx = 0;
    if (isReduced || p >= 0.745) {
      scrollPx = maxScroll;
    } else if (p >= 0.660) {
      scrollPx = lerp(need3, maxScroll, cell5Gate.value);
    } else if (p >= 0.350) {
      scrollPx = need3;
    } else if (p >= 0.310) {
      scrollPx = lerp(need3, maxScroll, out3Gate.value);
    } else if (p >= 0.240) {
      scrollPx = need3;
    } else if (p >= 0.120) {
      scrollPx = lerp(need1, need2, cell3Gate.value);
    } else if (p >= 0.065) {
      scrollPx = need1;
    } else {
      scrollPx = need0;
    }
    if (!isReduced) scrollPx = snapOffset(track, scrollPx, vh, maxScroll);

    const railH = thumb ? ((thumb.parentElement && thumb.parentElement.clientHeight) || vh) : 0;
    const sh = Math.max(vh, track.scrollHeight);
    const key = `${scrollPx.toFixed(1)}|${maxScroll.toFixed(1)}|${vh}|${sh}|${railH}`;
    if (key === lastTrackKey) return;
    lastTrackKey = key;

    track.style.transform = scrollPx > 0.5 ? `translate3d(0, ${(-scrollPx).toFixed(1)}px, 0)` : '';
    viewport.classList.toggle('is-scrolled', scrollPx > 2);
    if (thumb) {
      if (maxScroll <= 1) {
        thumb.style.opacity = '0';
      } else {
        const ratio = vh / sh;
        const thumbH = Math.max(24, Math.round(railH * ratio));
        const maxThumbY = Math.max(0, railH - thumbH);
        const frac = clamp01(scrollPx / maxScroll);
        thumb.style.opacity = '';
        thumb.style.height = `${thumbH}px`;
        thumb.style.transform = `translate3d(0, ${(frac * maxThumbY).toFixed(1)}px, 0)`;
      }
    }
  }

  // Deterministic render of the entire notebook from pinned progress p in [0, 1].
  let currentBaseStep = 0;
  let currentRunMode = 'idle';
  let currentStep = 0;

  function renderState(rawP, forceRender = false) {
    const p = clamp01(rawP);
    if (forceRender) {
      lastTrackKey = '';
      lastCursorKey = '';
      for (const c of cells) c.lastRevealMode = '';
    }

    if (p < 0.350 && manualActive) clearManual();

    // 1. Determine active cell, execution prompts, and kernel state.
    // Ordinary notebook cells (1, 2, 4) are already present at p = 0; Cells 1 and 2 start loaded.
    let activeIdx = 0;
    let busy = false;
    const prompts = ['[1]:', '[2]:', '[ ]:', '[ ]:', '[ ]:'];

    if (p < 0.068) {
      activeIdx = 0;
      if (p >= 0.058) {
        prompts[0] = '[*]:';
        busy = true;
      }
    } else if (p < 0.120) {
      activeIdx = 1;
      if (p >= 0.114) {
        prompts[1] = '[*]:';
        busy = true;
      }
    } else if (p < 0.240) {
      activeIdx = 2;
    } else if (p < 0.310) {
      activeIdx = 3;
    } else if (p < 0.350) {
      activeIdx = 2;
      prompts[2] = p < 0.320 ? '[*]:' : '[3]:';
      busy = p < 0.320;
    } else if (p < 0.660) {
      activeIdx = 3;
      prompts[2] = '[3]:';
      prompts[3] = '[*]:';
      busy = true;
    } else {
      activeIdx = 4;
      prompts[2] = '[3]:';
      prompts[3] = '[*]:';
      prompts[4] = p < 0.740 ? '[ ]:' : (p < 0.750 ? '[*]:' : '[5]:');
      busy = p >= 0.740 && p < 0.750;
    }

    // Update only the added Caliper lines (.cl.cl-new) and anchor cursors per cell.
    setCellNewRowsState(cells[0], p, {
      anchorStart: 0.00,
      showCursor: !reduced && p < 0.058,
      forceComplete: reduced,
    });
    setCellNewRowsState(cells[1], p, {
      anchorStart: 0.068,
      showCursor: !reduced && p >= 0.068 && p < 0.114,
      forceComplete: reduced,
    });
    setCellNewRowsState(cells[2], p, {
      revealStart: 0.120,
      revealEnd: 0.130,
      showCursor: !reduced && p >= 0.120 && p < 0.235,
      forceComplete: reduced,
    });
    updateCellReveal(cells[2], cell3Gate.value, reduced);
    setCellNewRowsState(cells[3], p, {
      anchorStart: 0.240,
      showCursor: !reduced && p >= 0.240 && p < 0.305,
      forceComplete: reduced,
    });
    setCellNewRowsState(cells[4], p, {
      revealStart: 0.660,
      revealEnd: 0.670,
      showCursor: !reduced && p >= 0.660 && p < 0.735,
      forceComplete: reduced,
    });
    updateCellReveal(cells[4], cell5Gate.value, reduced);

    for (let i = 0; i < cells.length; i += 1) {
      setCellMeta(cells[i], {
        promptText: prompts[i],
        active: i === activeIdx,
      });
    }
    updateKernel(busy);

    // 2. Cell 3 Output (Controls + 3 Live Widgets), driven by out3Gate.
    const out3K = reduced ? 1 : out3Gate.value;
    if (out3) {
      if (out3K <= 0.001) {
        out3.style.display = 'none';
        out3.style.opacity = '0';
        out3.style.maxHeight = ''; out3.style.visibility = '';
        out3.style.overflow = '';
      } else if (out3K < 0.999 && !reduced) {
        out3.style.display = '';
        out3.style.opacity = out3K.toFixed(4);
        out3.style.maxHeight = ''; out3.style.visibility = '';
        out3.style.overflow = '';
        const fullH = out3.offsetHeight;
        if (fullH > 0) {
          out3.style.overflow = 'hidden';
          openTo(out3, Math.ceil(fullH * out3K));
        }
      } else {
        out3.style.display = '';
        out3.style.opacity = '1';
        out3.style.maxHeight = ''; out3.style.visibility = '';
        out3.style.overflow = '';
      }
    }

    // 3. Cell 4 Output (diffusers tqdm progress bar), driven by out4Gate.
    const out4K = reduced ? 1 : out4Gate.value;
    if (out4) {
      if (out4K <= 0.001) {
        out4.style.display = 'none';
        out4.style.opacity = '0';
        out4.style.maxHeight = ''; out4.style.visibility = '';
        out4.style.overflow = '';
      } else {
        out4.style.display = '';
        out4.style.opacity = out4K >= 0.999 ? '1' : out4K.toFixed(4);
        if (out4K < 0.999 && !reduced) {
          out4.style.maxHeight = ''; out4.style.visibility = '';
          out4.style.overflow = '';
          const h4 = out4.offsetHeight;
          if (h4 > 0) {
            out4.style.overflow = 'hidden';
            openTo(out4, Math.ceil(h4 * out4K));
          }
        } else {
          out4.style.maxHeight = ''; out4.style.visibility = '';
          out4.style.overflow = '';
        }
        if (!colsMeasured || forceRender) measureCols();
      }
    }

    // 4. Cell 5 Output (compact interactive 3D latent_path points widget), driven by out5Gate.
    // The plate takes its full height from the first frame and only fades in. A height that grows while the track
    // scrolls to the new bottom leaves the plate hanging below the window until the scroll catches up.
    const out5K = reduced ? 1 : out5Gate.value;
    if (out5) {
      if (out5K <= 0.001) {
        // Hidden but laid out, so the track already scrolls to the final bottom before the plate appears.
        out5.style.display = '';
        out5.style.opacity = '0';
        out5.style.maxHeight = ''; out5.style.visibility = 'hidden';
        out5.style.overflow = '';
      } else if (out5K < 0.999 && !reduced) {
        out5.style.display = '';
        out5.style.opacity = out5K.toFixed(4);
        out5.style.maxHeight = ''; out5.style.visibility = '';
        out5.style.overflow = '';
      } else {
        out5.style.display = '';
        out5.style.opacity = '1';
        out5.style.maxHeight = ''; out5.style.visibility = '';
        out5.style.overflow = '';
      }
    }

    // 5. Step & Controls state (Beat 2 idle, Beat 3 running 1..24, Beat 4 paused at 24).
    let baseMode = 'idle';
    let baseStep = 0;
    const pauseK = reduced ? 1 : pauseGate.value;
    if (p >= 0.350 && p < 0.590) {
      const u = clamp01((p - 0.350) / (0.590 - 0.350));
      baseMode = 'running';
      baseStep = Math.max(1, Math.min(PAUSE_STEP, 1 + Math.floor(u * (PAUSE_STEP - 0.001))));
    } else if (p >= 0.590) {
      baseStep = PAUSE_STEP;
      baseMode = (reduced || pauseK >= 0.68) ? 'paused' : 'running';
    }

    currentBaseStep = baseStep;
    const infStep = manualActive && manualStep !== null ? manualStep : baseStep;
    const runMode = manualActive && manualPaused !== null
      ? (manualPaused ? 'paused' : 'running')
      : baseMode;
    currentStep = infStep;
    currentRunMode = runMode;

    if (out3K > 0.001) {
      updateControls(runMode, infStep);
      updateWidgets(infStep);
    }
    if (out4K > 0.001) {
      writeTqdm(infStep);
    }
    latent3d.setState({ active: out5K > 0.001, step: infStep || PAUSE_STEP, progress: p });

    // 6. Scroll inner track first so cursor coordinates reflect the updated layout.
    updateTrackScroll(p, reduced);
    updateCursor(pauseK, reduced || manualActive, 1 - cell5Gate.value);
  }

  // Interactive handlers for Pause / Resume / Step buttons.
  function activateManual() {
    visible = true;
    manualActive = true;
    clickScrollY = window.scrollY;
  }

  if (btnPause) {
    btnPause.addEventListener('click', () => {
      if (currentRunMode === 'idle') return;
      stopResumeTimer();
      activateManual();
      manualPaused = true;
      manualStep = currentStep > 0 ? currentStep : (currentBaseStep || PAUSE_STEP);
      renderState(reduced ? 1 : driver.p, true);
    });
  }

  if (btnResume) {
    btnResume.addEventListener('click', () => {
      if (currentRunMode === 'idle') return;
      stopResumeTimer();
      activateManual();
      manualPaused = false;
      const startStep = currentStep > 0 ? currentStep : (currentBaseStep || PAUSE_STEP);
      manualStep = startStep >= TOTAL_STEPS ? 1 : startStep;
      renderState(reduced ? 1 : driver.p, true);
      if (!reduced) {
        resumeTimer = setInterval(() => {
          if (!manualActive || manualPaused !== false || !visible || document.hidden) {
            stopResumeTimer();
            return;
          }
          if (manualStep >= TOTAL_STEPS) {
            stopResumeTimer();
            return;
          }
          manualStep += 1;
          renderState(driver.p);
          if (manualStep >= TOTAL_STEPS) stopResumeTimer();
        }, Math.round(1000 / INF_RATE));
      }
    });
  }

  if (btnStep) {
    btnStep.addEventListener('click', () => {
      if (currentRunMode === 'idle') return;
      stopResumeTimer();
      activateManual();
      const base = currentStep > 0 ? currentStep : (currentBaseStep || PAUSE_STEP);
      manualStep = Math.min(TOTAL_STEPS, base + 1);
      manualPaused = true;
      renderState(reduced ? 1 : driver.p, true);
    });
  }

  document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
      stopResumeTimer();
      latent3d.stop();
    } else {
      latent3d.setState({ active: reduced || out5Gate.value > 0.001, step: currentStep || PAUSE_STEP });
    }
  });

  // Scroll & handoff driver.
  const media = window.matchMedia('(prefers-reduced-motion: reduce)');
  let reduced = media.matches;
  let visible = false;
  let force = true;
  let raf = 0;
  let stickTop = 0;
  let lastPinned = -1;
  let lastHandoff = '';
  const driver = { p: 0 };

  // Plex Mono advances 0.6 em per character, so a line of n characters needs n * 0.6 * font size.
  function fitCode() {
    const input = section.querySelector('.nb-input');
    if (!input || !codeChars) return;
    panel.style.removeProperty('--fs');
    const cs = getComputedStyle(input);
    const base = parseFloat(cs.fontSize) || 12;
    const row = input.querySelector('.cl-c');
    const mark = input.querySelector('.cl-d');
    const padL = row ? parseFloat(getComputedStyle(row).paddingLeft) || 0 : 0;
    const markW = mark ? mark.offsetWidth : 0;
    const avail = input.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight) - padL - markW - 2;
    if (avail > 0 && codeChars * 0.6 * base > avail) {
      const fs = Math.max(7.5, Math.floor((avail / (codeChars * 0.6)) * 10) / 10);
      panel.style.setProperty('--fs', `${fs}px`);
    }
  }

  function measureLayout() {
    fitCode();
    stickTop = parseFloat(getComputedStyle(stage).top) || 0;
    colsMeasured = false;
    measureCols();
    lastTrackKey = '';
    lastCursorKey = '';
  }

  function paintHandoff() {
    if (reduced) return;
    const key = `${inGate.value.toFixed(4)}|${headGate.value.toFixed(4)}|${exitDimGate.value.toFixed(4)}|${exitHeadGate.value.toFixed(4)}|${exitFadeGate.value.toFixed(4)}`;
    if (key === lastHandoff) return;
    lastHandoff = key;

    const op = Math.min(inGate.value, 1 - exitFadeGate.value);
    const sc = 0.965 + 0.035 * inGate.value - 0.035 * exitDimGate.value;
    panel.style.opacity = op < 0.9995 ? op.toFixed(4) : '';
    panel.style.filter = exitDimGate.value > 0.0005 ? `brightness(${(1 - 0.52 * exitDimGate.value).toFixed(3)})` : '';
    panel.style.transform = Math.abs(sc - 1) > 0.0005 ? `scale(${sc.toFixed(4)})` : '';
    panel.style.pointerEvents = (inGate.value < 0.15 || exitDimGate.value > 0.5) ? 'none' : '';
    if (head) {
      const hOp = Math.min(headGate.value, 1 - exitHeadGate.value);
      head.style.opacity = hOp <= 0.0005 ? '0' : hOp >= 0.9995 ? '1' : hOp.toFixed(4);
    }
  }

  const inGate = makeGate(0.44, paintHandoff);
  const headGate = makeGate(0.28, paintHandoff);
  const exitDimGate = makeGate(0.42, paintHandoff);
  const exitHeadGate = makeGate(0.32, paintHandoff);
  const exitFadeGate = makeGate(0.28, paintHandoff);

  function syncGates(approach, pinned, exit, instant) {
    inGate.set(approach >= 0.16 || pinned > 0, instant);
    headGate.set(approach >= 0.85 || pinned > 0, instant);
    exitDimGate.set(exit >= 0.18, instant);
    exitHeadGate.set(exit >= 0.12, instant);
    exitFadeGate.set(exit >= 0.80, instant);

    cell3Gate.set(pinned >= 0.120, instant);
    out3Gate.set(pinned >= 0.315, instant);
    out4Gate.set(pinned >= 0.350, instant);
    pauseGate.set(pinned >= 0.590, instant);
    cell5Gate.set(pinned >= 0.660, instant);
    out5Gate.set(pinned >= 0.745, instant);

    for (let c = 0; c < cells.length; c += 1) {
      const rows = cells[c].newRows;
      for (let i = 0; i < rows.length; i += 1) {
        const r = rows[i];
        r.openGate.set(pinned >= r.openStart, instant);
      }
    }
  }

  function frame() {
    raf = 0;
    if (reduced) return;
    if (!visible && !force) return;

    if (manualActive && Math.abs(window.scrollY - clickScrollY) > 16) {
      clearManual();
      force = true;
    }

    const r = section.getBoundingClientRect();
    const stageH = stage.offsetHeight;
    const range = Math.max(1, section.offsetHeight - 2 * stageH);
    const approach = clamp01((window.innerHeight - r.top) / Math.max(1, window.innerHeight - stickTop));
    const pinned = clamp01((stickTop - r.top) / range);
    const exit = clamp01((stickTop - r.top - range) / Math.max(1, stageH));

    const gsap = window.gsap;
    const jumped = force || Math.abs(pinned - driver.p) > JUMP || !gsap;
    syncGates(approach, pinned, exit, jumped);

    if (jumped) {
      const wasForced = force;
      force = false;
      lastPinned = pinned;
      if (gsap) gsap.killTweensOf(driver);
      driver.p = pinned;
      renderState(driver.p, wasForced);
    } else if (pinned !== lastPinned) {
      lastPinned = pinned;
      gsap.to(driver, {
        p: pinned,
        duration: 0.24,
        ease: 'power2.out',
        overwrite: true,
        onUpdate: () => renderState(driver.p),
      });
    }
  }

  const request = () => {
    if (!raf) raf = requestAnimationFrame(frame);
  };

  function settle() {
    force = true;
    lastHandoff = '';
    request();
  }

  function applyMotionMode() {
    reduced = media.matches;
    const gsap = window.gsap;
    if (gsap) gsap.killTweensOf(driver);
    stopResumeTimer();
    if (reduced) {
      inGate.set(true, true);
      headGate.set(true, true);
      exitDimGate.set(false, true);
      exitHeadGate.set(false, true);
      exitFadeGate.set(false, true);
      cell3Gate.set(true, true);
      out3Gate.set(true, true);
      out4Gate.set(true, true);
      pauseGate.set(true, true);
      cell5Gate.set(true, true);
      out5Gate.set(true, true);
      for (const cell of cells) {
        for (const row of cell.newRows) row.openGate.set(true, true);
      }
      lastHandoff = 'R';
      panel.style.opacity = '';
      panel.style.filter = '';
      panel.style.transform = '';
      panel.style.pointerEvents = '';
      if (head) head.style.opacity = '';
      driver.p = 1;
      renderState(1, true);
    } else {
      force = true;
      lastHandoff = '';
      frame();
    }
  }

  // Lazy load the recorded Stable Diffusion 1.5 run when approaching the viewport.
  let wantData = false;
  let loading = false;

  function loadData() {
    if (loading || !wantData) return;
    loading = true;
    section.dataset.notebookData = 'loading';
    let recState = { ready: 0, total: 20, fraction: 0 };
    let pathDone = false;
    let pathFrac = 0;
    const syncGates = (uploading = false) => {
      const total = recState.total + 1;
      const ready = recState.ready + (pathDone ? 1 : 0);
      const fraction = (recState.fraction * recState.total + (pathDone ? 1 : pathFrac)) / Math.max(1, total);
      widgetsGate?.setProgress(ready, total, { fraction, uploading });
      plot3dGate?.setProgress(ready, total, { fraction, uploading });
    };
    const run = async () => {
      try {
        const base = new URL(DATA_URL, document.baseURI);
        const pathTask = fetchBlobWithProgress(
          new URL('latent-path.json', base),
          'latent-path.json',
          (f) => { pathFrac = f * 0.9; syncGates(); },
        ).then((b) => b.text()).then((text) => {
          const parsed = JSON.parse(text);
          if (!parsed || !Array.isArray(parsed.points) || !parsed.points.length) {
            throw new Error('latent-path.json: missing trajectory points');
          }
          pathDone = true;
          pathFrac = 1;
          syncGates();
          return parsed;
        });
        const mod = await import(DATA_MODULE_URL);
        const [r, pathResp] = await Promise.all([
          mod.loadRecording(base, {
            onProgress: (p) => {
              recState = p;
              syncGates();
            },
          }),
          pathTask,
        ]);
        syncGates(true);
        rec = r;
        viridisRgba = mod.VIRIDIS_RGBA;
        latentPathData = pathResp;
        latent3d.setData(latentPathData.points, mod.VIRIDIS_RGBA, latentPathData);
        stepToEval.clear();
        if (Array.isArray(rec.steps)) {
          for (let i = 0; i < rec.steps.length; i += 1) {
            stepToEval.set(rec.steps[i].inference_step, i);
          }
        }
        lastWidgetKey = '';
        if (reduced) renderState(1, true);
        else renderState(driver.p, true);
        latent3d.resize();
        requestAnimationFrame(() => {
          widgetsGate?.reveal();
          plot3dGate?.reveal();
          section.dataset.notebookData = 'ready';
        });
      } catch (err) {
        section.dataset.notebookData = 'error';
        section.classList.add('is-static');
        widgetsGate?.fail('The recorded notebook views did not load. Reload the page to try again.');
        plot3dGate?.fail('The recorded trajectory did not load. Reload the page to try again.');
      }
    };
    if (visible) {
      void run();
      return;
    }
    const idle = window.requestIdleCallback || ((fn) => setTimeout(fn, 1));
    idle(() => { void run(); }, { timeout: 1500 });
  }

  const warmFonts = () => {
    if (document.fonts) document.fonts.load('400 13px "Plex Mono"', '█');
  };

  window.addEventListener('load', loadData);
  new IntersectionObserver((entries) => {
    const now = entries[entries.length - 1].isIntersecting;
    if (now) {
      warmFonts();
      wantData = true;
      loadData();
    }
    if (now !== visible) {
      visible = now;
      if (!now) {
        stopResumeTimer();
        latent3d.stop();
        settle();
      } else {
        request();
        latent3d.setState({ active: reduced || out5Gate.value > 0.001, step: currentStep || PAUSE_STEP });
      }
    }
  }, { rootMargin: '100% 0px' }).observe(section);

  if (typeof ResizeObserver === 'function' && viewport) {
    let lastVpW = viewport.clientWidth;
    let lastVpH = viewport.clientHeight;
    new ResizeObserver(() => {
      const w = viewport.clientWidth;
      const h = viewport.clientHeight;
      if (w === lastVpW && h === lastVpH) return;
      lastVpW = w;
      lastVpH = h;
      measureLayout();
      latent3d.resize();
      if (reduced) renderState(1, true);
      else settle();
    }).observe(viewport);
  }

  window.addEventListener('scroll', request, { passive: true });
  window.addEventListener('resize', () => {
    measureLayout();
    latent3d.resize();
    if (reduced) renderState(1, true);
    else settle();
  }, { passive: true });

  if (media.addEventListener) media.addEventListener('change', applyMotionMode);
  else media.addListener(applyMotionMode);

  if (document.fonts && document.fonts.ready) {
    document.fonts.ready.then(() => {
      measureLayout();
      if (reduced) renderState(1, true);
      else settle();
    });
  }

  measureLayout();
  applyMotionMode();
}

function initAll() {
  document.querySelectorAll('[data-notebook-scroll]').forEach(mountNotebook);
}

if (window.gsap || document.readyState !== 'loading') {
  initAll();
} else {
  document.addEventListener('DOMContentLoaded', initAll, { once: true });
}
