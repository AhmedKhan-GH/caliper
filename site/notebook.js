// Scroll-driven notebook section for Python Integration.
// Scrubs four notebook cells, live heatmap/x0 widgets from the recorded Stable Diffusion 1.5 run,
// a real diffusers tqdm bar, and a mid-run Pause handoff into the 3D U-Net section.
// The markup in index.html represents the final state for no-JS and reduced-motion viewers.

const DATA_URL = 'assets/diffusion/';
const DATA_MODULE_URL = './unet-data.js?v=202611301030';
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

  // Measure each code line's exact character length from the HTML markup at startup.
  const cells = [1, 2, 3, 4].map((index) => {
    const el = q(`[data-nb-cell="${index}"]`);
    const prompt = q(`[data-nb-prompt="${index}"]`);
    const code = q(`[data-nb-code="${index}"]`);
    const rows = code ? [...code.querySelectorAll('.cl')].map((row) => {
      const ty = row.querySelector('.ty');
      const cur = row.querySelector('.cur');
      const len = ty ? ty.textContent.replace(/\r?\n/g, '').length : 0;
      return { row, cur, len, lastChars: -1, lastCur: null };
    }) : [];
    let totalChars = 0;
    let lastNonEmpty = -1;
    for (let i = 0; i < rows.length; i += 1) {
      if (rows[i].len > 0) {
        totalChars += rows[i].len;
        lastNonEmpty = i;
      }
    }
    return {
      index,
      el,
      prompt,
      rows,
      totalChars: Math.max(1, totalChars),
      lastNonEmpty,
      lastPrompt: null,
      lastActive: null,
      lastOpacity: null,
    };
  });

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
      slot.info.textContent = `${d.res}×${d.res}  ${fmt(lo)} … ${fmt(hi)}`;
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

  // Cell typing helpers with DOM write memoization.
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
  function setCellTyping(cell, progress, showCursor) {
    const u = clamp01(progress);
    if (u <= 0) {
      let firstNonEmpty = -1;
      for (let i = 0; i < cell.rows.length; i += 1) {
        const r = cell.rows[i];
        setRowChars(r, 0);
        if (firstNonEmpty === -1 && r.len > 0) firstNonEmpty = i;
      }
      for (let i = 0; i < cell.rows.length; i += 1) {
        setRowCursor(cell.rows[i], showCursor && i === firstNonEmpty);
      }
      return;
    }
    if (u >= 1) {
      for (let i = 0; i < cell.rows.length; i += 1) {
        const r = cell.rows[i];
        setRowChars(r, r.len);
        setRowCursor(r, showCursor && i === cell.lastNonEmpty);
      }
      return;
    }
    let remaining = u * cell.totalChars;
    let cursorRow = -1;
    for (let i = 0; i < cell.rows.length; i += 1) {
      const r = cell.rows[i];
      if (r.len === 0) {
        setRowChars(r, 0);
        continue;
      }
      if (remaining >= r.len) {
        setRowChars(r, r.len);
        remaining -= r.len;
      } else {
        setRowChars(r, Math.min(r.len, Math.max(0, Math.round(remaining))));
        if (cursorRow === -1) cursorRow = i;
        remaining = 0;
      }
    }
    if (cursorRow === -1 && showCursor && cell.lastNonEmpty >= 0) {
      cursorRow = cell.lastNonEmpty;
    }
    for (let i = 0; i < cell.rows.length; i += 1) {
      setRowCursor(cell.rows[i], showCursor && i === cursorRow);
    }
  }
  function setCellMeta(cell, { promptText, active, opacity }) {
    if (cell.prompt && cell.lastPrompt !== promptText) {
      cell.lastPrompt = promptText;
      cell.prompt.textContent = promptText;
    }
    if (cell.el && cell.lastActive !== active) {
      cell.lastActive = active;
      cell.el.classList.toggle('is-active', active);
    }
    if (cell.el) {
      const opStr = opacity >= 0.9995 ? '' : opacity <= 0.0005 ? '0' : opacity.toFixed(4);
      if (cell.lastOpacity !== opStr) {
        cell.lastOpacity = opStr;
        cell.el.style.opacity = opStr;
      }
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

  // Scripted pointer cursor for Beat 4 (Pause click).
  let lastCursorKey = '';
  function updateCursor(p, hide) {
    if (!cursor || !btnPause) return;
    if (hide || p < 0.74) {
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

    if (p < 0.79) {
      const u = clamp01((p - 0.74) / 0.05);
      const k = ease(u);
      x = lerp(targetX + 54, targetX, k);
      y = lerp(targetY + 34, targetY, k);
      op = clamp01(u / 0.35);
    } else if (p < 0.82) {
      const u = clamp01((p - 0.79) / 0.03);
      const dip = Math.sin(u * Math.PI);
      x = targetX;
      y = targetY + dip * 1.5;
      sc = 1 - 0.12 * dip;
      pressing = true;
    } else {
      const u = clamp01((p - 0.82) / 0.06);
      const k = ease(u);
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

  function cellBottomRel(el) {
    if (!el) return 0;
    const top = el.offsetParent === track ? track.offsetTop + el.offsetTop : el.offsetTop;
    return top + el.offsetHeight;
  }

  function updateTrackScroll(p, activeIdx, isReduced) {
    if (!viewport || !track) return;
    const vh = viewport.clientHeight;
    if (!(vh > 0)) return;
    const maxScroll = computeMaxScroll();

    let scrollPx = 0;
    if (isReduced || p >= 0.36) {
      scrollPx = maxScroll;
    } else if (p >= 0.30) {
      const c4 = cells[3] && cells[3].el;
      const startNeed = c4 ? Math.max(0, cellBottomRel(c4) + 12 - vh) : 0;
      const startScroll = Math.min(maxScroll, startNeed);
      scrollPx = lerp(startScroll, maxScroll, ease((p - 0.30) / 0.06));
    } else {
      const activeEl = cells[activeIdx] && cells[activeIdx].el;
      const need = activeEl ? Math.max(0, cellBottomRel(activeEl) + 12 - vh) : 0;
      scrollPx = Math.min(maxScroll, need);
    }

    const railH = thumb ? ((thumb.parentElement && thumb.parentElement.clientHeight) || vh) : 0;
    const sh = Math.max(vh, track.scrollHeight);
    const key = `${scrollPx.toFixed(1)}|${maxScroll.toFixed(1)}|${vh}|${sh}|${railH}`;
    if (key === lastTrackKey) return;
    lastTrackKey = key;

    track.style.transform = scrollPx > 0.5 ? `translate3d(0, ${(-scrollPx).toFixed(1)}px, 0)` : '';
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
    }

    if (p < 0.36 && manualActive) clearManual();

    // 1. Determine cell typing progress, prompts, active cell, and kernel state.
    let activeIdx = 0;
    let busy = false;
    const prompts = ['[ ]:', '[ ]:', '[ ]:', '[ ]:'];
    const typing = [0, 0, 0, 0];
    const showCur = [false, false, false, false];
    const opacities = [1, 0, 0, 0];

    if (p < 0.06) {
      activeIdx = 0;
      typing[0] = clamp01(p / 0.054);
      if (p >= 0.054) {
        prompts[0] = '[*]:';
        busy = true;
      } else {
        showCur[0] = true;
      }
    } else if (p < 0.13) {
      activeIdx = 1;
      prompts[0] = '[1]:';
      typing[0] = 1;
      opacities[1] = ease((p - 0.06) / 0.006);
      typing[1] = clamp01((p - 0.06) / 0.064);
      if (p >= 0.124) {
        prompts[1] = '[*]:';
        busy = true;
      } else {
        showCur[1] = true;
      }
    } else if (p < 0.20) {
      activeIdx = 2;
      prompts[0] = '[1]:';
      prompts[1] = '[2]:';
      typing[0] = 1;
      typing[1] = 1;
      opacities[1] = 1;
      opacities[2] = ease((p - 0.13) / 0.006);
      typing[2] = clamp01((p - 0.13) / 0.07);
      showCur[2] = true;
    } else if (p < 0.28) {
      activeIdx = 3;
      prompts[0] = '[1]:';
      prompts[1] = '[2]:';
      typing[0] = 1;
      typing[1] = 1;
      typing[2] = 1;
      opacities[1] = 1;
      opacities[2] = 1;
      opacities[3] = ease((p - 0.20) / 0.006);
      typing[3] = clamp01((p - 0.20) / 0.08);
      showCur[3] = true;
    } else if (p < 0.36) {
      activeIdx = 2;
      prompts[0] = '[1]:';
      prompts[1] = '[2]:';
      prompts[2] = p < 0.31 ? '[*]:' : '[3]:';
      busy = p < 0.31;
      typing[0] = 1;
      typing[1] = 1;
      typing[2] = 1;
      typing[3] = 1;
      opacities[1] = 1;
      opacities[2] = 1;
      opacities[3] = 1;
    } else {
      activeIdx = 3;
      prompts[0] = '[1]:';
      prompts[1] = '[2]:';
      prompts[2] = '[3]:';
      prompts[3] = '[*]:';
      busy = true;
      typing[0] = 1;
      typing[1] = 1;
      typing[2] = 1;
      typing[3] = 1;
      opacities[1] = 1;
      opacities[2] = 1;
      opacities[3] = 1;
    }

    for (let i = 0; i < 4; i += 1) {
      setCellTyping(cells[i], typing[i], !reduced && showCur[i]);
      setCellMeta(cells[i], {
        promptText: prompts[i],
        active: i === activeIdx,
        opacity: reduced ? 1 : opacities[i],
      });
    }
    updateKernel(busy);

    // 2. Cell 3 Output (Controls + 3 Live Widgets).
    if (out3) {
      if (p < 0.31) {
        out3.style.display = 'none';
        out3.style.opacity = '0';
        out3.style.maxHeight = '';
        out3.style.overflow = '';
      } else if (p < 0.36 && !reduced) {
        const openK = ease((p - 0.31) / 0.05);
        out3.style.display = '';
        out3.style.opacity = openK.toFixed(4);
        out3.style.maxHeight = '';
        out3.style.overflow = '';
        const fullH = out3.offsetHeight;
        if (fullH > 0) {
          out3.style.overflow = 'hidden';
          out3.style.maxHeight = `${Math.ceil(fullH * openK)}px`;
        }
      } else {
        out3.style.display = '';
        out3.style.opacity = '1';
        out3.style.maxHeight = '';
        out3.style.overflow = '';
      }
    }

    // 3. Cell 4 Output (diffusers tqdm progress bar).
    if (out4) {
      if (p < 0.36) {
        out4.style.display = 'none';
        out4.style.opacity = '0';
        out4.style.maxHeight = '';
        out4.style.overflow = '';
      } else {
        out4.style.display = '';
        out4.style.opacity = '1';
        if (p < 0.375 && !reduced) {
          const open4 = ease((p - 0.36) / 0.015);
          out4.style.maxHeight = '';
          out4.style.overflow = '';
          const h4 = out4.offsetHeight;
          if (h4 > 0) {
            out4.style.overflow = 'hidden';
            out4.style.maxHeight = `${Math.ceil(h4 * open4)}px`;
          }
        } else {
          out4.style.maxHeight = '';
          out4.style.overflow = '';
        }
        if (!colsMeasured || forceRender) measureCols();
      }
    }

    // 4. Step & Controls state (Beat 2 idle, Beat 3 running 1..24, Beat 4 paused at 24).
    let baseMode = 'idle';
    let baseStep = 0;
    if (p >= 0.36 && p < 0.74) {
      const u = clamp01((p - 0.36) / (0.74 - 0.36));
      baseMode = 'running';
      baseStep = Math.max(1, Math.min(PAUSE_STEP, 1 + Math.floor(u * (PAUSE_STEP - 0.001))));
    } else if (p >= 0.74) {
      baseStep = PAUSE_STEP;
      baseMode = p >= 0.80 ? 'paused' : 'running';
    }

    currentBaseStep = baseStep;
    const infStep = manualActive && manualStep !== null ? manualStep : baseStep;
    const runMode = manualActive && manualPaused !== null
      ? (manualPaused ? 'paused' : 'running')
      : baseMode;
    currentStep = infStep;
    currentRunMode = runMode;

    if (p >= 0.31) {
      updateControls(runMode, infStep);
      updateWidgets(infStep);
    }
    if (p >= 0.36) {
      writeTqdm(infStep);
    }

    // 5. Scroll inner track first so cursor coordinates reflect the updated layout.
    updateTrackScroll(p, activeIdx, reduced);
    updateCursor(p, reduced || manualActive);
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

  function measureLayout() {
    stickTop = parseFloat(getComputedStyle(stage).top) || 0;
    colsMeasured = false;
    measureCols();
    lastTrackKey = '';
    lastCursorKey = '';
  }

  function applyHandoff(approach, exit) {
    const key = `${approach.toFixed(4)}|${exit.toFixed(4)}`;
    if (key === lastHandoff) return;
    lastHandoff = key;

    if (approach < 0.9995) {
      const eq = ease(approach);
      const inOp = clamp01(approach / 0.12);
      panel.style.opacity = inOp < 0.9995 ? inOp.toFixed(4) : '';
      panel.style.filter = '';
      panel.style.transform = eq < 0.9995 ? `scale(${lerp(0.965, 1, eq).toFixed(4)})` : '';
      panel.style.pointerEvents = inOp < 0.15 ? 'none' : '';
      if (head) head.style.opacity = '0';
    } else if (exit > 0.0005) {
      const ex = ease(exit);
      const outOp = 1 - clamp01((exit - 0.82) / 0.16);
      panel.style.opacity = outOp < 0.9995 ? outOp.toFixed(4) : '';
      panel.style.filter = `brightness(${(1 - 0.52 * ex).toFixed(3)})`;
      panel.style.transform = `scale(${(1 - 0.035 * ex).toFixed(4)})`;
      panel.style.pointerEvents = exit > 0.5 ? 'none' : '';
      if (head) head.style.opacity = exit >= 0.9995 ? '0' : '1';
    } else {
      panel.style.opacity = '';
      panel.style.filter = '';
      panel.style.transform = '';
      panel.style.pointerEvents = '';
      if (head) head.style.opacity = '1';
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

    applyHandoff(approach, exit);

    const gsap = window.gsap;
    if (force || Math.abs(pinned - driver.p) > JUMP || !gsap) {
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
        duration: 0.32,
        ease: 'power3.out',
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
        else settle();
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
