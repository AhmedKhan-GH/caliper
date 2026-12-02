// Scroll-driven notebook section for Python Integration.
// Rises after #model; ordinary notebook code is already present in Cells 1, 2, and 4. Scroll
// inserts and types only the Caliper lines (with green diff marks) and the new widget cell
// (Cell 3), runs the live heatmap/x0 widgets, diffusers tqdm bar, and mid-run Pause beat, then
// hands off into Native Workspace (#attribution).
// The markup in index.html represents the final state for no-JS and reduced-motion viewers.

import { snapOffset, openTo } from './line-snap.js?v=202611302030';

const DATA_URL = 'assets/diffusion/';
const DATA_MODULE_URL = './unet-data.js?v=202612021500';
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
  const controls = q('[data-nb-controls]');
  const badge = q('[data-nb-badge]');
  const btnPause = q('[data-nb-btn="pause"]');
  const btnResume = q('[data-nb-btn="resume"]');
  const btnStep = q('[data-nb-btn="step"]');
  const cursor = q('[data-nb-cursor]');

  const tqdmEl = q('[data-nb-tqdm]');
  const probe = q('[data-nb-probe]');

  const dots = ['conv_in', 'us2', 'x0'].map((id) => q(`[data-nb-dot="${id}"]`)).filter(Boolean);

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

  const cells = [1, 2, 3, 4].map((index) => {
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
    const isNewCell = Boolean(el && el.hasAttribute('data-nb-new-cell')) || index === 3;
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
    };
  });

  // Precompute deterministic open/type intervals for each cell's .cl.cl-new rows.
  buildRowSchedule(cells[0].newRows, 0.015, 0.068, { fixedOpenSpan: 0.010 });
  buildRowSchedule(cells[1].newRows, 0.085, 0.132, { fixedOpenSpan: 0.010 });
  buildRowSchedule(cells[2].newRows, 0.150, 0.275, { firstRowPreOpened: true, openWeight: 6 });
  buildRowSchedule(cells[3].newRows, 0.285, 0.352, { firstRowPreOpened: false, openWeight: 7 });

  const cell3Gate = makeGate(0.38, scheduleGateRender);
  const out3Gate = makeGate(0.45, scheduleGateRender);
  const out4Gate = makeGate(0.32, scheduleGateRender);
  const pauseGate = makeGate(0.52, scheduleGateRender);

  if (cursor) {
    cursor.style.left = '0px';
    cursor.style.top = '0px';
    cursor.style.pointerEvents = 'none';
  }

  for (const btn of [btnPause, btnResume, btnStep]) {
    if (btn) btn.disabled = false;
  }

  // Recording data (loaded lazily when section approaches the viewport).
  let rec = null;
  let viridisRgba = null;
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

    // Cell 3 reveal window: row 0 is already open (--open: 1) with its diff mark fading in,
    // cursor ready at column 0, and subsequent rows closed until typing reaches them.
    if (revealStart >= 0 && p >= revealStart && p < revealEnd) {
      const revealK = cell3Gate.value;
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

  let lastCell3Mode = '';
  function updateCell3Reveal(cell, isReduced) {
    if (!cell || !cell.el) return;
    const el = cell.el;
    const revealK = isReduced ? 1 : cell3Gate.value;
    if (revealK <= 0.001 && !isReduced) {
      if (lastCell3Mode === 'hidden') return;
      lastCell3Mode = 'hidden';
      el.style.display = 'none';
      el.style.opacity = '0';
      el.style.maxHeight = ''; el.style.visibility = '';
      el.style.marginBottom = '';
      el.style.overflow = '';
    } else if (revealK < 0.999 && !isReduced) {
      lastCell3Mode = 'reveal';
      const gap = track ? (parseFloat(getComputedStyle(track).rowGap) || 8) : 8;
      el.style.display = '';
      el.style.opacity = revealK.toFixed(4);
      el.style.maxHeight = ''; el.style.visibility = '';
      el.style.marginBottom = '';
      el.style.overflow = '';
      const fullH = el.offsetHeight;
      if (fullH > 0) {
        el.style.overflow = 'hidden';
        openTo(el, Math.ceil(fullH * revealK));
        el.style.marginBottom = `${(-gap * (1 - revealK)).toFixed(1)}px`;
      }
    } else {
      if (lastCell3Mode === 'shown') return;
      lastCell3Mode = 'shown';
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
  function updateCursor(pk, hide) {
    if (!cursor || !btnPause) return;
    if (hide || pk <= 0.001) {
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
    if (isReduced || p >= 0.42) {
      scrollPx = maxScroll;
    } else if (p >= 0.355) {
      scrollPx = lerp(need3, maxScroll, out3Gate.value);
    } else if (p >= 0.28) {
      scrollPx = need3;
    } else if (p >= 0.14) {
      scrollPx = lerp(need1, need2, cell3Gate.value);
    } else if (p >= 0.075) {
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
      lastCell3Mode = '';
    }

    if (p < 0.42 && manualActive) clearManual();

    // 1. Determine active cell, execution prompts, and kernel state.
    // Ordinary notebook cells (1, 2, 4) are already present at p = 0; Cells 1 and 2 start loaded.
    let activeIdx = 0;
    let busy = false;
    const prompts = ['[1]:', '[2]:', '[ ]:', '[ ]:'];

    if (p < 0.078) {
      activeIdx = 0;
      if (p >= 0.068) {
        prompts[0] = '[*]:';
        busy = true;
      }
    } else if (p < 0.14) {
      activeIdx = 1;
      if (p >= 0.132) {
        prompts[1] = '[*]:';
        busy = true;
      }
    } else if (p < 0.28) {
      activeIdx = 2;
    } else if (p < 0.355) {
      activeIdx = 3;
    } else if (p < 0.42) {
      activeIdx = 2;
      prompts[2] = p < 0.365 ? '[*]:' : '[3]:';
      busy = p < 0.365;
    } else {
      activeIdx = 3;
      prompts[2] = '[3]:';
      prompts[3] = '[*]:';
      busy = true;
    }

    // Update only the added Caliper lines (.cl.cl-new) and anchor cursors per cell.
    setCellNewRowsState(cells[0], p, {
      anchorStart: 0.00,
      showCursor: !reduced && p < 0.068,
      forceComplete: reduced,
    });
    setCellNewRowsState(cells[1], p, {
      anchorStart: 0.078,
      showCursor: !reduced && p >= 0.078 && p < 0.132,
      forceComplete: reduced,
    });
    setCellNewRowsState(cells[2], p, {
      revealStart: 0.14,
      revealEnd: 0.15,
      showCursor: !reduced && p >= 0.14 && p < 0.275,
      forceComplete: reduced,
    });
    updateCell3Reveal(cells[2], reduced);
    setCellNewRowsState(cells[3], p, {
      anchorStart: 0.28,
      showCursor: !reduced && p >= 0.28 && p < 0.352,
      forceComplete: reduced,
    });

    for (let i = 0; i < 4; i += 1) {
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

    // 4. Step & Controls state (Beat 2 idle, Beat 3 running 1..24, Beat 4 paused at 24).
    let baseMode = 'idle';
    let baseStep = 0;
    const pauseK = reduced ? 1 : pauseGate.value;
    if (p >= 0.42 && p < 0.82) {
      const u = clamp01((p - 0.42) / (0.82 - 0.42));
      baseMode = 'running';
      baseStep = Math.max(1, Math.min(PAUSE_STEP, 1 + Math.floor(u * (PAUSE_STEP - 0.001))));
    } else if (p >= 0.82) {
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

    // 5. Scroll inner track first so cursor coordinates reflect the updated layout.
    updateTrackScroll(p, reduced);
    updateCursor(pauseK, reduced || manualActive);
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
    if (document.hidden) stopResumeTimer();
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
    const markW = mark ? mark.getBoundingClientRect().width : 0;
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

    cell3Gate.set(pinned >= 0.14, instant);
    out3Gate.set(pinned >= 0.36, instant);
    out4Gate.set(pinned >= 0.42, instant);
    pauseGate.set(pinned >= 0.82, instant);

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
    if (loading || !wantData || document.readyState !== 'complete') return;
    loading = true;
    section.dataset.notebookData = 'loading';
    const idle = window.requestIdleCallback || ((fn) => setTimeout(fn, 1));
    idle(async () => {
      try {
        const { loadRecording, VIRIDIS_RGBA } = await import(DATA_MODULE_URL);
        const r = await loadRecording(new URL(DATA_URL, document.baseURI));
        rec = r;
        viridisRgba = VIRIDIS_RGBA;
        stepToEval.clear();
        if (Array.isArray(rec.steps)) {
          for (let i = 0; i < rec.steps.length; i += 1) {
            stepToEval.set(rec.steps[i].inference_step, i);
          }
        }
        section.dataset.notebookData = 'ready';
        lastWidgetKey = '';
        if (reduced) renderState(1, true);
        else renderState(driver.p, true);
      } catch (err) {
        section.dataset.notebookData = 'error';
        section.classList.add('is-static');
      }
    }, { timeout: 1500 });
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
        settle();
      } else {
        request();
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
      if (reduced) renderState(1, true);
      else settle();
    }).observe(viewport);
  }

  window.addEventListener('scroll', request, { passive: true });
  window.addEventListener('resize', () => {
    measureLayout();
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
