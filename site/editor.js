// Python integration section. One paused GSAP timeline, set by the scroll position.
// The markup in index.html is the final state. This file sets the starting states and scrubs to the end.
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

  // Timeline layout in abstract seconds. The approach (the window moves in) takes the first A seconds.
  // The pinned range takes the other D seconds. P(x) maps a pinned fraction to a time.
  const A = 1;
  const D = 9;
  const T = A + D;
  const P = (x) => A + x * D;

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

  // Values that the timeline drives. apply() turns them into DOM writes, and skips unchanged values.
  const S = { c1: 0, c2: 0, cmd: 0, comp: 0, inf: 0, ln: 1, col: 1 };
  const last = {};
  function put(key, value, write) {
    if (last[key] === value) return;
    last[key] = value;
    write(value);
  }
  function writeBar(el, parts) {
    for (let i = 0; i < 3; i += 1) el.children[i].textContent = parts[i];
  }
  function apply() {
    put('c1', Math.round(S.c1), (v) => rowA.style.setProperty('--chars', v));
    put('c2', Math.round(S.c2), (v) => rowB.style.setProperty('--chars', v));
    put('cmd', Math.round(S.cmd), (v) => { cmdEl.textContent = CMD.slice(0, v); });
    const comp = Math.min(7, Math.floor(S.comp));
    const inf = Math.min(50, Math.floor(S.inf));
    put('comp', `${comp}:${cols}`, () => writeBar(compEl, compLine(comp)));
    put('inf', `${inf}:${cols}`, () => writeBar(infEl, infLine(inf)));
    const col = S.ln === 3 ? Math.round(S.c1) + 1 : S.ln === 9 ? Math.round(S.c2) + 1 : S.col;
    put('pos', `${S.ln}:${col}`, () => { posEl.textContent = `Ln ${S.ln}, Col ${col}`; });
  }

  // Terminal width in columns: the width of the output box divided by the width of 1ch.
  function measure() {
    const width = parseFloat(getComputedStyle(pre).width);
    const ch = parseFloat(getComputedStyle(probe).width) / 1000;
    if (!(width > 0 && ch > 0)) return;
    const next = Math.max(24, Math.floor(width / ch) - 1); // one column stays free for the cursor
    if (next !== cols) { cols = next; apply(); }
  }

  // Starting states.
  gsap.set([rowA, rowB], { '--open': 0, '--ln-inc': 0 });
  gsap.set([lineOf(compEl), lineOf(infEl)], { opacity: 0 });
  gsap.set(num(rowB), { color: '#5d5951' });
  tcur[2].classList.remove('is-on');

  const tl = gsap.timeline({ paused: true, onUpdate: apply });

  // 1. The window moves into place (the approach).
  tl.fromTo(win,
    { opacity: 0, y: 60, scale: 0.94, rotationX: 10, transformPerspective: 1600, transformOrigin: '50% 0%' },
    { opacity: 1, y: 0, scale: 1, rotationX: 0, duration: A, ease: 'expo.out' }, 0);

  // 2. The script shows (pinned 0.00 to 0.16).
  const b0 = P(0);
  tl.fromTo(exSel, { opacity: 0 }, { opacity: 1, duration: 0.3, ease: 'power2.inOut' }, b0);
  tl.fromTo(exName, { color: '#c1baaa' }, { color: '#e8e0d0', duration: 0.3, ease: 'power2.inOut' }, b0);
  tl.fromTo(tab, { opacity: 0, x: -8 }, { opacity: 1, x: 0, duration: 0.45, ease: 'power3.out' }, b0 + 0.1);
  tl.fromTo(baseRows, { opacity: 0, filter: 'blur(4px)' },
    { opacity: 1, filter: 'blur(0px)', duration: 0.4, ease: 'power2.out', stagger: 0.04 }, b0 + 0.25);

  // 3. Caliper goes in (pinned 0.20 to 0.58).
  const move = (from, to, at) => {
    tl.to(num(from), { color: '#5d5951', duration: 0.15, ease: 'power2.inOut' }, at);
    tl.to(num(to), { color: '#c1baaa', duration: 0.15, ease: 'power2.inOut' }, at);
  };
  const open = (row, at) => {
    tl.set(row, { '--ln-inc': 1 }, at);
    tl.to(row, { '--open': 1, duration: 0.2, ease: 'power2.out' }, at);
    tl.fromTo(diff(row), { opacity: 0 }, { opacity: 1, duration: 0.15, ease: 'power2.inOut' }, at + 0.05);
  };
  const c0 = P(0.2);
  tl.set(curs(row2), { opacity: 1 }, c0);
  tl.set(S, { ln: 2, col: 46 }, c0);
  tl.to(num(row2), { color: '#c1baaa', duration: 0.15, ease: 'power2.inOut' }, c0);
  open(rowA, c0 + 0.25);
  const tA = c0 + 0.5;
  tl.set(curs(row2), { opacity: 0 }, tA);
  tl.set(curs(rowA), { opacity: 1 }, tA);
  tl.set(dot, { opacity: 1 }, tA);
  tl.set(S, { ln: 3 }, tA);
  move(row2, rowA, tA);
  tl.fromTo(S, { c1: 0 }, { c1: 14, duration: 0.7, ease: 'none' }, tA);
  const tJ = tA + 0.95;
  tl.set(curs(rowA), { opacity: 0 }, tJ);
  tl.set(curs(row8), { opacity: 1 }, tJ);
  tl.set(S, { ln: 8, col: 12 }, tJ);
  move(rowA, row8, tJ);
  open(rowB, tJ + 0.25);
  const tB = tJ + 0.55;
  tl.set(curs(row8), { opacity: 0 }, tB);
  tl.set(curs(rowB), { opacity: 1 }, tB);
  tl.set(S, { ln: 9 }, tB);
  move(row8, rowB, tB);
  tl.fromTo(S, { c2: 0 }, { c2: 24, duration: 1.2, ease: 'none' }, tB);

  // 4. Save (about 0.60). The dirty dot goes away.
  tl.to(dot, { opacity: 0, duration: 0.15, ease: 'power2.inOut' }, P(0.6));

  // 5. Run (pinned 0.62 to 1.00).
  const r0 = P(0.62);
  tl.set(curs(rowB), { opacity: 0 }, r0);
  tl.fromTo(term, { yPercent: 100 }, { yPercent: 0, duration: 0.5, ease: 'power3.out' }, r0);
  const tc = r0 + 0.45;
  const show = (el, on, at) => tl.set(el, { opacity: on ? 1 : 0 }, at);
  show(tcur[0], true, tc);
  tl.fromTo(S, { cmd: 0 }, { cmd: CMD.length, duration: 0.5, ease: 'none' }, tc);
  const enter = tc + 0.62;
  show(tcur[0], false, enter);
  show(lineOf(compEl), true, enter);
  show(tcur[1], true, enter);
  const cb = enter + 0.18;
  tl.fromTo(S, { comp: 0 }, { comp: 8, duration: 0.72, ease: 'none' }, cb);
  const ib = cb + 0.82;
  show(tcur[1], false, ib);
  show(lineOf(infEl), true, ib);
  show(tcur[2], true, ib);
  tl.fromTo(S, { inf: 0 }, { inf: 51, duration: P(0.95) - ib, ease: 'none' }, ib);
  tl.set({}, {}, T); // hold the last state to the end

  // Scroll driver. The approach is 0 when the section top is at the viewport bottom and 1 when the stage pins.
  const media = window.matchMedia('(prefers-reduced-motion: reduce)');
  let reduced = media.matches;
  let visible = false;
  let force = true;
  let raf = 0;
  let stickTop = 0;
  let lastP = -1;
  let lastExit = -1;
  const JUMP = 0.2;

  // Shrink the code font on narrow windows so that the longest line fits instead of being cut off.
  // Plex Mono advances 0.6 em per character. The longest line is read from the markup once, before typing.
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
    const offset = t.getBoundingClientRect().left - edView.getBoundingClientRect().left;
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
    const p = (approach * A + pinned * D) / T;
    if (force || Math.abs(p - tl.progress()) > JUMP) {
      force = false;
      lastP = p;
      gsap.killTweensOf(tl);
      tl.progress(p);
      apply();
    } else if (p !== lastP) {
      lastP = p;
      gsap.to(tl, { progress: p, duration: 0.4, ease: 'power3.out', overwrite: true });
    }
    if (exit !== lastExit) {
      lastExit = exit;
      if (exit > 0.0005) {
        const k = exit * exit * (3 - 2 * exit);
        const op = 1 - clamp01((exit - 0.82) / 0.16);
        frameEl.style.opacity = op < 0.9995 ? op.toFixed(4) : '';
        frameEl.style.filter = `brightness(${(1 - 0.52 * k).toFixed(3)})`;
        frameEl.style.transform = `scale(${(1 - 0.035 * k).toFixed(4)})`;
        frameEl.style.pointerEvents = exit > 0.5 ? 'none' : '';
        if (headEl) headEl.style.opacity = exit >= 0.9995 ? '0' : '';
      } else {
        frameEl.style.opacity = '';
        frameEl.style.filter = '';
        frameEl.style.transform = '';
        frameEl.style.pointerEvents = '';
        if (headEl) headEl.style.opacity = '';
      }
    }
  }
  const request = () => { if (!raf) raf = requestAnimationFrame(frame); };
  function settle() {
    force = true;
    lastExit = -1;
    request();
  }
  function motion() {
    reduced = media.matches;
    gsap.killTweensOf(tl);
    if (reduced) {
      lastExit = -1;
      frameEl.style.opacity = '';
      frameEl.style.filter = '';
      frameEl.style.transform = '';
      frameEl.style.pointerEvents = '';
      if (headEl) headEl.style.opacity = '';
      tl.progress(1);
      apply();
    } else settle();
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
  window.addEventListener('resize', () => { layout(); if (reduced) { apply(); } else settle(); });
  if (media.addEventListener) media.addEventListener('change', motion); else media.addListener(motion);
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => { layout(); motion(); });

  layout();
  apply();
  motion();
})();
