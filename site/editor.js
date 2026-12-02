// Python integration section. Discrete UI beats (window entrance, file open, new lines, dirty indicator, terminal
// drawer, section handoff) play as crisp fast-to-slow ease-out transitions at scroll thresholds and reverse cleanly on
// scroll up. Continuous parts (code typing, command typing, tqdm bars) scrub smoothly with scroll position.
// The markup in index.html is the final state.
(() => {
  'use strict';
  const gsap = window.gsap;
  const section = document.querySelector('[data-editor-scroll]');
  if (!gsap || !section) return;

  const stage = section.querySelector('.editor-stage');
  const q = (s) => section.querySelector(s);
  const frameEl = q('[data-editor-frame]') || stage;
  const headEl = q('[data-editor-head]');
  const clamp01 = (v) => Math.min(1, Math.max(0, v));

  const win = q('.editor-window');
  const exRow = q('[data-ex-file]');
  const exSel = exRow.querySelector('.ex-sel');
  const exName = exRow.querySelector('.ex-name');
  const tab = q('[data-tab]');
  const dot = q('[data-dot]');
  const code = q('[data-code]');
  const rows = [...code.children];
  const rowA = q('[data-row="a"]');
  const rowB = q('[data-row="b"]');
  const row2 = q('[data-line="2"]');
  const row8 = q('[data-line="8"]');
  const baseRows = rows.filter((r) => r !== rowA && r !== rowB);
  const num = (r) => r.querySelector('.cl-n');
  const diff = (r) => r.querySelector('.cl-d i');
  const curs = (r) => r.querySelector('.cur');
  const term = q('[data-term]');
  const pre = q('[data-pre]');
  const probe = q('.t-probe');
  const cmdEl = q('[data-cmd]');
  const compEl = q('[data-bar="comp"]');
  const infEl = q('[data-bar="inf"]');
  const lineOf = (el) => el.parentElement;
  const tcur = [0, 1, 2].map((i) => q(`[data-tcur="${i}"]`));
  const posEl = q('[data-pos]');

  // Terminal text. Each bar line is a pure function of its count and the terminal width.
  const CMD = 'python generate.py';
  const PARTS = ' ▏▎▍▌▋▊▉';
  const COMP_RATE = [0, 9.68, 16.21, 21.87, 26.04, 28.92, 30.73, 29.25];
  const INF_RATE = 4.81;
  const pad2 = (v) => String(v).padStart(2, '0');
  const clock = (s) => `${pad2(Math.floor(Math.floor(s) / 60))}:${pad2(Math.floor(s) % 60)}`;
  let cols = 80;

  function tqdm(desc, n, total, rate, elapsed) {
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
  const compLine = (n) => tqdm('Loading pipeline components...', n, 7, COMP_RATE[n], 0);
  const infLine = (n) => tqdm('', n, 50, INF_RATE, n / INF_RATE);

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

  // Memoized DOM writer.
  const last = {};
  function put(key, value, write) {
    if (last[key] === value) return;
    last[key] = value;
    write(value);
  }
  function writeBar(el, parts) {
    for (let i = 0; i < 3; i += 1) el.children[i].textContent = parts[i];
  }

  // Discrete gates for editor UI beats.
  gsap.set(win, { transformPerspective: 1600, transformOrigin: '50% 0%' });
  const winGate = makeGate(0.48, (v) => {
    if (v >= 0.9995) {
      win.style.opacity = '';
      win.style.transform = '';
    } else {
      win.style.opacity = v.toFixed(4);
      const y = (1 - v) * 44;
      const sc = 0.96 + 0.04 * v;
      const rx = (1 - v) * 7;
      win.style.transform = `perspective(1600px) translate3d(0, ${y.toFixed(2)}px, 0) scale(${sc.toFixed(4)}) rotateX(${rx.toFixed(2)}deg)`;
    }
  });

  const scriptGate = makeGate(0.46, (v) => {
    const selOp = clamp01(v * 1.6);
    exSel.style.opacity = selOp >= 0.999 ? '' : selOp.toFixed(3);
    exName.style.color = selOp > 0.5 ? '#e8e0d0' : '#c1baaa';
    const tabK = clamp01((v - 0.08) / 0.55);
    tab.style.opacity = tabK >= 0.999 ? '' : tabK.toFixed(3);
    tab.style.transform = tabK >= 0.999 ? '' : `translateX(${((1 - tabK) * -8).toFixed(2)}px)`;
    const n = baseRows.length;
    for (let i = 0; i < n; i += 1) {
      const start = (i / Math.max(1, n)) * 0.45;
      const rk = clamp01((v - start) / 0.55);
      const r = baseRows[i];
      r.style.opacity = rk >= 0.999 ? '' : rk.toFixed(3);
      r.style.filter = rk >= 0.999 ? '' : `blur(${((1 - rk) * 3).toFixed(2)}px)`;
    }
  });

  function makeRowGate(row) {
    const d = diff(row);
    return makeGate(0.34, (v) => {
      const open = v <= 0.0005 ? '0' : v >= 0.9995 ? '1' : v.toFixed(4);
      row.style.setProperty('--open', open);
      row.style.setProperty('--ln-inc', v > 0.01 ? '1' : '0');
      if (d) {
        const dop = clamp01(v * 1.4);
        d.style.opacity = dop <= 0.001 ? '0' : dop >= 0.999 ? '' : dop.toFixed(3);
      }
    });
  }
  const rowAGate = makeRowGate(rowA);
  const rowBGate = makeRowGate(rowB);

  const dotGate = makeGate(0.24, (v) => {
    dot.style.opacity = v <= 0.001 ? '0' : v.toFixed(3);
  });

  const termGate = makeGate(0.42, (v) => {
    if (v >= 0.9995) {
      term.style.transform = '';
    } else {
      term.style.transform = `translate3d(0, ${((1 - v) * 100).toFixed(2)}%, 0)`;
    }
  });

  const compRowGate = makeGate(0.26, (v) => {
    lineOf(compEl).style.opacity = v <= 0.001 ? '0' : v >= 0.999 ? '' : v.toFixed(3);
  });
  const infRowGate = makeGate(0.26, (v) => {
    lineOf(infEl).style.opacity = v <= 0.001 ? '0' : v >= 0.999 ? '' : v.toFixed(3);
  });

  let exitDimVal = 0;
  let exitFadeVal = 0;
  function paintExit() {
    if (exitDimVal <= 0.0005 && exitFadeVal <= 0.0005) {
      frameEl.style.opacity = '';
      frameEl.style.filter = '';
      frameEl.style.transform = '';
      frameEl.style.pointerEvents = '';
      if (headEl) headEl.style.opacity = '';
      return;
    }
    const op = 1 - exitFadeVal;
    frameEl.style.opacity = op < 0.9995 ? op.toFixed(4) : '';
    frameEl.style.filter = `brightness(${(1 - 0.52 * exitDimVal).toFixed(3)})`;
    frameEl.style.transform = `scale(${(1 - 0.035 * exitDimVal).toFixed(4)})`;
    frameEl.style.pointerEvents = exitDimVal > 0.5 ? 'none' : '';
    if (headEl) headEl.style.opacity = exitFadeVal >= 0.95 ? '0' : '';
  }
  const exitDimGate = makeGate(0.42, (v) => { exitDimVal = v; paintExit(); });
  const exitFadeGate = makeGate(0.28, (v) => { exitFadeVal = v; paintExit(); });

  // Continuous state driven by smoothed pinned progress p in [0, 1].
  const driver = { p: 0 };
  function applyContinuous(rawP, isReduced = false) {
    const p = isReduced ? 1 : clamp01(rawP);
    const c1 = isReduced ? 14 : Math.round(clamp01((p - 0.13) / 0.16) * 14);
    const c2 = isReduced ? 24 : Math.round(clamp01((p - 0.37) / 0.19) * 24);
    const cmd = isReduced ? CMD.length : Math.round(clamp01((p - 0.65) / 0.08) * CMD.length);
    const comp = isReduced ? 7 : Math.min(7, Math.floor(clamp01((p - 0.74) / 0.09) * 8));
    const inf = isReduced ? 50 : Math.min(50, Math.floor(clamp01((p - 0.84) / 0.12) * 51));

    put('c1', c1, (v) => rowA.style.setProperty('--chars', v));
    put('c2', c2, (v) => rowB.style.setProperty('--chars', v));
    put('cmd', cmd, (v) => { cmdEl.textContent = CMD.slice(0, v); });
    put('comp', `${comp}:${cols}`, () => writeBar(compEl, compLine(comp)));
    put('inf', `${inf}:${cols}`, () => writeBar(infEl, infLine(inf)));

    let activeCur = 'none';
    let ln = 9;
    let col = 25;
    if (!isReduced) {
      if (p < 0.10) { activeCur = 'none'; ln = 1; col = 1; }
      else if (p < 0.13) { activeCur = 'row2'; ln = 2; col = 46; }
      else if (p < 0.32) { activeCur = 'rowA'; ln = 3; col = c1 + 1; }
      else if (p < 0.37) { activeCur = 'row8'; ln = 8; col = 12; }
      else if (p < 0.61) { activeCur = 'rowB'; ln = 9; col = c2 + 1; }
      else { activeCur = 'term'; ln = 9; col = 25; }
    }

    put('cur', activeCur, (mode) => {
      curs(row2).style.opacity = mode === 'row2' ? '1' : '0';
      curs(rowA).style.opacity = mode === 'rowA' ? '1' : '0';
      curs(row8).style.opacity = mode === 'row8' ? '1' : '0';
      curs(rowB).style.opacity = mode === 'rowB' ? '1' : '0';
      num(row2).style.color = mode === 'row2' ? '#c1baaa' : '#5d5951';
      num(rowA).style.color = mode === 'rowA' ? '#c1baaa' : '#5d5951';
      num(row8).style.color = mode === 'row8' ? '#c1baaa' : '#5d5951';
      num(rowB).style.color = (mode === 'rowB' || mode === 'term' || isReduced) ? '#c1baaa' : '#5d5951';
    });

    const termCur = isReduced ? 2 : (p < 0.64 ? -1 : p < 0.74 ? 0 : p < 0.84 ? 1 : 2);
    put('tcur', termCur, (idx) => {
      for (let i = 0; i < 3; i += 1) {
        tcur[i].style.opacity = i === idx ? '1' : '0';
        tcur[i].classList.toggle('is-on', i === idx);
      }
    });

    put('pos', `${ln}:${col}`, () => { posEl.textContent = `Ln ${ln}, Col ${col}`; });
  }

  // Terminal width in columns: the width of the output box divided by the width of 1ch.
  function measure() {
    const width = parseFloat(getComputedStyle(pre).width);
    const ch = parseFloat(getComputedStyle(probe).width) / 1000;
    if (!(width > 0 && ch > 0)) return;
    const next = Math.max(24, Math.floor(width / ch) - 1); // one column stays free for the cursor
    if (next !== cols) { cols = next; applyContinuous(driver.p, reduced); }
  }

  // Scroll driver.
  const media = window.matchMedia('(prefers-reduced-motion: reduce)');
  let reduced = media.matches;
  let visible = false;
  let force = true;
  let raf = 0;
  let stickTop = 0;
  let lastPinned = -1;
  const JUMP = 0.22;

  const edWindow = q('.editor-window');
  const edView = q('.ed-view');
  const codeChars = Math.max(0, ...[...section.querySelectorAll('.ed-view .cl-t')]
    .map((e) => e.textContent.replace(/\s+$/, '').length));
  function fitCode() {
    if (!edWindow || !edView || !codeChars) return;
    edWindow.style.removeProperty('--fs');
    const t = edView.querySelector('.cl-t');
    if (!t) return;
    const base = parseFloat(getComputedStyle(edView).fontSize) || 12;
    // The offset is measured on screen, where a zoomed or scaled window draws larger than its CSS pixels.
    const box = edView.getBoundingClientRect();
    const scale = edView.offsetWidth > 0 ? box.width / edView.offsetWidth : 1;
    const offset = (t.getBoundingClientRect().left - box.left) / scale;
    const avail = edView.clientWidth - offset - 4;
    if (avail > 0 && codeChars * 0.6 * base > avail) {
      const fs = Math.max(7.5, Math.floor((avail / (codeChars * 0.6)) * 10) / 10);
      edWindow.style.setProperty('--fs', `${fs}px`);
    }
  }

  function layout() {
    fitCode();
    stickTop = parseFloat(getComputedStyle(stage).top) || 0;
    measure();
  }

  function syncGates(approach, pinned, exit, instant) {
    winGate.set(approach >= 0.18 || pinned > 0, instant);
    scriptGate.set(approach >= 0.68 || pinned > 0, instant);
    rowAGate.set(pinned >= 0.10, instant);
    rowBGate.set(pinned >= 0.34, instant);
    dotGate.set(pinned >= 0.13 && pinned < 0.59, instant);
    termGate.set(pinned >= 0.61, instant);
    compRowGate.set(pinned >= 0.74, instant);
    infRowGate.set(pinned >= 0.84, instant);
    exitDimGate.set(exit >= 0.18, instant);
    exitFadeGate.set(exit >= 0.80, instant);
  }

  function frame() {
    raf = 0;
    if (reduced) return;
    if (!visible && !force) return;
    const r = section.getBoundingClientRect();
    const stageH = stage.offsetHeight;
    const range = Math.max(1, section.offsetHeight - 2 * stageH);
    const approach = clamp01((window.innerHeight - r.top) / Math.max(1, window.innerHeight - stickTop));
    const pinned = clamp01((stickTop - r.top) / range);
    const exit = clamp01((stickTop - r.top - range) / Math.max(1, stageH));
    const jumped = force || Math.abs(pinned - driver.p) > JUMP;

    syncGates(approach, pinned, exit, jumped);

    if (jumped) {
      force = false;
      lastPinned = pinned;
      gsap.killTweensOf(driver);
      driver.p = pinned;
      applyContinuous(driver.p, false);
    } else if (pinned !== lastPinned) {
      lastPinned = pinned;
      gsap.to(driver, {
        p: pinned,
        duration: 0.24,
        ease: 'power2.out',
        overwrite: true,
        onUpdate: () => applyContinuous(driver.p, false),
      });
    }
  }
  const request = () => { if (!raf) raf = requestAnimationFrame(frame); };
  function settle() {
    force = true;
    request();
  }
  function motion() {
    reduced = media.matches;
    gsap.killTweensOf(driver);
    if (reduced) {
      winGate.set(true, true);
      scriptGate.set(true, true);
      rowAGate.set(true, true);
      rowBGate.set(true, true);
      dotGate.set(false, true);
      termGate.set(true, true);
      compRowGate.set(true, true);
      infRowGate.set(true, true);
      exitDimGate.set(false, true);
      exitFadeGate.set(false, true);
      driver.p = 1;
      for (const k of Object.keys(last)) delete last[k];
      applyContinuous(1, true);
    } else {
      for (const k of Object.keys(last)) delete last[k];
      settle();
    }
  }

  const warm = () => { if (document.fonts) document.fonts.load('400 13px "Plex Mono"', '█'); };
  new IntersectionObserver((entries) => {
    const now = entries[entries.length - 1].isIntersecting;
    if (now) warm();
    if (now !== visible) {
      visible = now;
      if (!now) settle(); else request();
    }
  }, { rootMargin: '100% 0px' }).observe(section);

  window.addEventListener('scroll', request, { passive: true });
  window.addEventListener('resize', () => { layout(); if (reduced) { applyContinuous(1, true); } else settle(); });
  if (media.addEventListener) media.addEventListener('change', motion); else media.addListener(motion);
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => { layout(); motion(); });

  layout();
  motion();
})();
