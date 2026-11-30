// Word Attribution section (demo 3). One paused GSAP timeline, set by the scroll position.
// The Agent asks for a piece, the code streams in, the Word Attribution panel opens over the reef image,
// and Caliper Web shows the same panel. The Three.js view (attribution-view.js) loads lazily like demo 1.
const gsap = window.gsap;
const section = document.querySelector('[data-attrib-scroll]');

if (gsap && section) {
  const DATA_URL = new URL('assets/attribution/', document.baseURI);
  const VIEW_URL = './attribution-view.js?v=202611300100';

  const q = (s, r = section) => r.querySelector(s);
  const clamp01 = (v) => Math.min(1, Math.max(0, v));
  const stage = q('.at-stage');
  const stack = q('.at-stack');
  const appWrap = q('.at-appwrap');
  const app = q('.at-app');
  const web = q('.at-web');
  const page = q('[data-at-page]');
  const attrPanel = q('[data-at-attr]');
  const pbody = q('[data-at-pbody]');
  const codePanel = q('[data-at-code]');
  const user = q('[data-at-user]');
  const typed = q('[data-at-typed]');
  const steps = [...section.querySelectorAll('[data-at-step]')];
  const filesEl = q('[data-at-files]');
  const tabsEl = q('[data-at-tabs]');
  const halfEl = q('[data-at-half]');
  const viewEl = q('[data-at-view]');
  const linesEl = q('[data-at-lines]');
  const QUESTION = user.textContent.trim();

  // The web page shows a copy of the panel at the same CSS size. It is cloned before the WebGL canvas exists.
  const clonePanel = attrPanel.cloneNode(true);
  clonePanel.removeAttribute('data-at-attr');
  const cloneBody = clonePanel.querySelector('[data-at-pbody]');
  cloneBody.removeAttribute('data-at-pbody');
  const clone = document.createElement('div');
  clone.className = 'at-clone';
  clone.appendChild(clonePanel);
  page.appendChild(clone);
  const mirror = document.createElement('canvas');
  mirror.className = 'at-mirror';
  cloneBody.appendChild(mirror);
  const mctx = mirror.getContext('2d');
  const both = (sel) => [q(sel, attrPanel), q(sel, clonePanel)];
  const evEls = both('[data-at-ev]');
  const tsEls = both('[data-at-ts]');

  // Timeline layout in abstract seconds. The approach takes the first A seconds, the pinned range the other D.
  const A = 1;
  const D = 9;
  const T = A + D;
  const P = (x) => A + x * D;
  // Beat fractions of the pinned range.
  const F = {
    q0: 0.0, q1: 0.08, send: 0.095,
    plan0: 0.105, plan1: 0.2,
    codeOpen: 0.2, code0: 0.235, code1: 0.45,
    attr0: 0.46, chips0: 0.5, chips1: 0.54, reveal0: 0.54, reveal1: 0.565, ev0: 0.565, ev1: 0.74,
    sel0: 0.76, sel1: 0.86,
    web0: 0.865, web1: 0.97,
  };
  const APP_SCALE = 0.8;
  const mobile = window.matchMedia('(max-width: 760px)');

  // Values that the timeline drives. apply() turns them into DOM and view writes.
  const S = { qc: 0, send: 0, plan: 0, code: 0, chips: 0, reveal: 0, ev: 1, heat: 0, flow: 0, focus: 0, ag: 38, web: 0 };

  // ---- Data: view, bundle, piece files ----
  let view = null;
  let data = null;
  let files = [];
  let fileStart = [];
  let fileCost = 0;

  // ---- Code tokenizers (Python, TOML, WGSL) ----
  const esc = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  const PY_KW = new Set('False None True and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield'.split(' '));
  const WG_KW = new Set('alias break case const const_assert continue continuing default diagnostic discard else enable false fn for if let loop override requires return struct switch true var while'.split(' '));
  const WG_TYPE = /^(?:f32|f16|i32|u32|bool|vec[234][fiuh]?|mat[234]x[234][fh]?|array|atomic|ptr|sampler|sampler_comparison|texture_[a-z0-9_]+)$/;
  const RULES = {
    python: [
      ['c', '#[^\\n]*'],
      ['s', '[rRbBfFuU]{0,2}(?:"""[\\s\\S]*?"""|\'\'\'[\\s\\S]*?\'\'\'|"(?:\\\\.|[^"\\\\\\n])*"|\'(?:\\\\.|[^\'\\\\\\n])*\')'],
      ['n', '\\b\\d[\\d_]*(?:\\.\\d*)?(?:[eE][+-]?\\d+)?|\\.\\d+(?:[eE][+-]?\\d+)?'],
      ['id', '[A-Za-z_][A-Za-z0-9_]*'],
      ['p', '[^\\sA-Za-z0-9_]'],
    ],
    toml: [
      ['c', '#[^\\n]*'],
      ['s', '"""[\\s\\S]*?"""|\'\'\'[\\s\\S]*?\'\'\'|"(?:\\\\.|[^"\\\\\\n])*"|\'[^\'\\n]*\''],
      ['m', '^[ \\t]*\\[\\[?[^\\]\\n]*\\]\\]?'],
      ['n', '[+-]?\\b\\d[\\d_]*(?:\\.\\d+)?(?:[eE][+-]?\\d+)?'],
      ['id', '[A-Za-z_][A-Za-z0-9_-]*'],
      ['p', '[^\\sA-Za-z0-9_]'],
    ],
    wgsl: [
      ['c', '//[^\\n]*|/\\*[\\s\\S]*?\\*/'],
      ['a', '@[A-Za-z_]\\w*'],
      ['n', '\\b0[xX][0-9a-fA-F]+[ui]?|\\b\\d[\\d_]*\\.?\\d*(?:[eE][+-]?\\d+)?[fhui]?|\\.\\d+(?:[eE][+-]?\\d+)?[fh]?'],
      ['id', '[A-Za-z_][A-Za-z0-9_]*'],
      ['p', '[^\\sA-Za-z0-9_]'],
    ],
  };
  const COMPILED = {};
  for (const lang of Object.keys(RULES)) {
    COMPILED[lang] = new RegExp(RULES[lang].map((r) => `(${r[1]})`).join('|'), 'gm');
  }

  // Class of an identifier from its neighbours. text is the whole file, i the start and j the end of the word.
  function classify(lang, text, i, j, depth) {
    const w = text.slice(i, j);
    const next = /^\s*(\S?)(\S?)/.exec(text.slice(j, j + 24));
    const nc = next ? next[1] : '';
    const prev = /(\S+)\s*$/.exec(text.slice(Math.max(0, i - 24), i));
    const pv = prev ? prev[1] : '';
    if (lang === 'python') {
      const ls = text.lastIndexOf('\n', i - 1) + 1;
      const inImport = /^\s*(?:from|import)\b/.test(text.slice(ls, i));
      if (PY_KW.has(w)) return 'k';
      if (inImport) return 'm';
      if (pv === 'def') return 'f';
      if (pv === 'class') return 'm';
      if (nc === '(') return /^[A-Z]/.test(w) ? 'm' : 'f';
      if (nc === '.' && !pv.endsWith('.')) return 'm';
      if (depth > 0 && nc === '=' && next[2] !== '=') return 'a';
      if (/^[A-Z]/.test(w)) return 'm';
      return '';
    }
    if (lang === 'toml') {
      if (w === 'true' || w === 'false') return 'k';
      if (nc === '=') return 'a';
      return '';
    }
    if (WG_KW.has(w)) return 'k';
    if (WG_TYPE.test(w) || /^[A-Z]/.test(w)) return 'm';
    if (nc === '(' && !pv.endsWith('.')) return 'f';
    return '';
  }

  // Returns lines, each an array of [class, text].
  function tokenize(text, lang) {
    const rules = RULES[lang];
    const re = COMPILED[lang];
    const out = [];
    let at = 0;
    let depth = 0;
    const push = (cls, s) => {
      if (!s) return;
      const last = out[out.length - 1];
      if (last && last[0] === cls) last[1] += s; else out.push([cls, s]);
    };
    re.lastIndex = 0;
    let m;
    while ((m = re.exec(text))) {
      if (m[0] === '') { re.lastIndex += 1; continue; }
      push('', text.slice(at, m.index));
      let g = 1;
      while (m[g] === undefined) g += 1;
      let cls = rules[g - 1][0];
      if (cls === 'id') cls = classify(lang, text, m.index, m.index + m[0].length, depth);
      if (cls === 'p') { if ('([{'.includes(m[0])) depth += 1; else if (')]}'.includes(m[0])) depth = Math.max(0, depth - 1); }
      push(cls, m[0]);
      at = m.index + m[0].length;
    }
    push('', text.slice(at));
    const lines = [[]];
    for (const [cls, s] of out) {
      s.split('\n').forEach((part, k) => {
        if (k > 0) lines.push([]);
        if (part) lines[lines.length - 1].push([cls, part]);
      });
    }
    return lines;
  }
  const spanOf = (cls, s) => (cls ? `<span class="${cls}">${esc(s)}</span>` : esc(s));
  const lineHtml = (line) => line.map(([c, s]) => spanOf(c, s)).join('');
  function partialHtml(line, k) {
    let left = k;
    let html = '';
    for (const [c, s] of line) {
      if (left <= 0) break;
      html += spanOf(c, left >= s.length ? s : s.slice(0, left));
      left -= s.length;
    }
    return html;
  }

  const HALF = {
    Derive: 'Derive · runs in the model process',
    Draw: 'Draw · runs in the viewer',
    Manifest: 'Manifest',
    Shared: 'Shared · used by both halves',
  };
  const LINE_BASE = 8; // every line has a small cost so that short and blank lines still take a moment

  function prepareFile(f) {
    const text = f.text.replace(/\r\n/g, '\n').replace(/\n+$/, '');
    f.lines = RULES[f.lang] ? tokenize(text, f.lang) : text.split('\n').map((s) => (s ? [['', s]] : []));
    f.len = f.lines.map((l) => l.reduce((n, t) => n + t[1].length, 0));
    f.html = f.lines.map(lineHtml);
    f.at = [];
    let c = 0;
    for (const n of f.len) { f.at.push(c); c += n + LINE_BASE; }
    f.cost = c;
  }

  // ---- Piece UI: tabs, file lines, code rows ----
  let tabEls = [];
  let fileEls = [];
  let rows = [];
  let rowKey = [];
  const cs = { file: -1, line: -1 };
  let lh = 18;
  let viewH = 0;

  function buildPieceUi() {
    tabEls = files.map((f) => {
      const t = document.createElement('span');
      t.className = 'at-tab';
      t.textContent = f.tab || f.path;
      tabsEl.appendChild(t);
      return t;
    });
    fileEls = files.map((f) => {
      const row = document.createElement('div');
      row.className = 'at-file';
      row.style.display = 'none';
      const p = document.createElement('span');
      p.className = 'at-fp';
      p.textContent = f.path;
      const h = document.createElement('span');
      h.className = 'at-fh';
      h.textContent = f.half;
      row.append(p, h);
      filesEl.appendChild(row);
      return row;
    });
    fileStart = [];
    let c = 0;
    for (const f of files) { fileStart.push(c); c += f.cost; }
    fileCost = c;
  }

  function buildRows(fi) {
    const f = files[fi];
    linesEl.textContent = '';
    rows = f.lines.map((_, j) => {
      const r = document.createElement('div');
      r.className = 'at-cl';
      r.style.display = 'none';
      const n = document.createElement('span');
      n.className = 'at-ln';
      n.textContent = String(j + 1);
      const t = document.createElement('span');
      t.className = 'at-ct';
      r.append(n, t);
      linesEl.appendChild(r);
      return r;
    });
    rowKey = rows.map(() => -1);
    cs.file = fi;
    cs.line = -1;
    tabEls.forEach((t, i) => t.classList.toggle('is-on', i === fi));
    halfEl.textContent = HALF[f.half] || f.half;
    const t = tabEls[fi];
    tabsEl.scrollLeft = Math.max(0, t.offsetLeft + t.offsetWidth - tabsEl.clientWidth);
  }

  // The code state is a pure function of the stream position pos (0 to fileCost).
  function renderCode() {
    if (!files.length) return;
    const pos = S.code * fileCost;
    let fi = files.length - 1;
    while (fi > 0 && pos < fileStart[fi]) fi -= 1;
    if (cs.file !== fi) buildRows(fi);
    const f = files[fi];
    const local = pos - fileStart[fi];
    let line = f.lines.length - 1;
    let ch = f.len[line];
    let caret = false;
    if (S.code < 1) {
      line = 0;
      while (line < f.lines.length - 1 && local >= f.at[line + 1]) line += 1;
      ch = Math.max(0, Math.min(f.len[line], Math.floor(local - f.at[line])));
      caret = local - f.at[line] <= f.len[line];
    }
    const n = rows.length;
    const lo = Math.max(0, Math.min(cs.line, line) - 1);
    const hi = Math.min(n - 1, Math.max(cs.line, line) + 1);
    for (let j = lo; j <= hi; j += 1) {
      let key;
      if (j > line) key = -1;
      else if (j < line || (ch >= f.len[j] && !caret)) key = -2;
      else key = ch * 2 + (caret ? 1 : 0);
      if (key === rowKey[j]) continue;
      rowKey[j] = key;
      const r = rows[j];
      if (key === -1) { r.style.display = 'none'; continue; }
      r.style.display = '';
      r.lastChild.innerHTML = key === -2 ? f.html[j] : partialHtml(f.lines[j], ch) + (caret ? '<i class="at-cur"></i>' : '');
    }
    cs.line = line;
    const visibleRows = Math.max(1, Math.floor((viewH - 16) / lh));
    const off = Math.max(0, line + 1 - (visibleRows - 2));
    put('off', `${off}:${lh}`, () => { linesEl.style.transform = off ? `translate3d(0, ${-off * lh}px, 0)` : ''; });
    // The Agent lists a file when its stream starts.
    for (let i = 0; i < files.length; i += 1) {
      const on = pos > fileStart[i];
      put(`f${i}`, on, () => { fileEls[i].style.display = on ? '' : 'none'; });
    }
  }

  // ---- DOM writes ----
  const last = {};
  function put(key, value, write) {
    if (last[key] === value) return;
    last[key] = value;
    write(value);
  }

  function apply() {
    const pf = (tl.time() - A) / D;
    // Question: it types into the input, then moves into the transcript.
    const nq = Math.round(S.qc);
    const sent = S.send > 0;
    put('typed', sent ? '' : nq, () => { typed.textContent = sent ? '' : QUESTION.slice(0, nq); });
    put('user', S.send.toFixed(3), () => {
      user.style.display = sent ? '' : 'none';
      user.style.opacity = S.send;
      user.style.transform = `translateY(${(1 - S.send) * 6}px)`;
    });
    // Plan: four steps, one after another.
    steps.forEach((el, i) => {
      const k = clamp01(S.plan - i);
      put(`s${i}`, k.toFixed(3), () => {
        el.style.display = k > 0 ? '' : 'none';
        el.style.opacity = k;
        el.style.transform = `translateY(${(1 - k) * 6}px)`;
      });
    });
    renderCode();
    // Which panel has focus.
    const focus = pf < F.codeOpen ? 'agent' : pf < F.attr0 ? 'code' : 'attr';
    put('focus', focus, (v) => { app.dataset.focus = v; });
    // Word Attribution panel: chips, readout, mirror.
    for (let i = 0; i < 7; i += 1) {
      const k = clamp01(S.chips - i * 0.7);
      put(`in${i}`, k.toFixed(3), () => section.style.setProperty(`--at-in${i}`, k));
    }
    put('focusv', S.focus.toFixed(3), () => section.style.setProperty('--at-focus', S.focus));
    put('ag', S.ag.toFixed(2), () => app.style.setProperty('--at-ag', S.ag));
    const ev = Math.max(1, Math.min(51, Math.round(S.ev)));
    if (data) {
      const rec = data.bundle.evaluations[ev - 1];
      put('ev', ev, () => {
        evEls.forEach((e) => { e.textContent = `Evaluation ${ev} of ${data.count}`; });
        tsEls.forEach((e) => { e.textContent = `Timestep ${rec.timestep}`; });
      });
    }
    // Caliper Web: the app moves left and the browser window comes in.
    put('web', `${S.web.toFixed(3)}:${mobile.matches}`, () => {
      const w = S.web;
      if (mobile.matches) {
        web.style.transform = `translate3d(0, ${(1 - w) * 104}%, 0)`;
        appWrap.style.transform = '';
      } else {
        web.style.transform = `translate3d(${(1 - w) * 70}%, 0, 0)`;
        appWrap.style.transform = w ? `translate3d(${-(1 - APP_SCALE) * 50 * w}%, 0, 0) scale(${1 - (1 - APP_SCALE) * w})` : '';
      }
      web.style.opacity = Math.min(1, w * 3);
      web.style.visibility = w > 0 ? 'visible' : 'hidden';
    });
    if (view) drive(ev);
  }

  // ---- View ----
  let layoutKey = '';
  let lastSize = '';
  let dirty = true;
  const rel = (el) => {
    let x = 0;
    let y = 0;
    let n = el;
    while (n && n !== pbody) { x += n.offsetLeft; y += n.offsetTop; n = n.offsetParent; }
    return { x, y, w: el.offsetWidth, h: el.offsetHeight };
  };
  function layoutView() {
    const chips = [...pbody.querySelectorAll('.at-chip')].map(rel);
    const image = rel(pbody.querySelector('.at-img'));
    const key = JSON.stringify([image, chips, pbody.offsetWidth, pbody.offsetHeight]);
    if (key === layoutKey && !dirty) return;
    layoutKey = key;
    dirty = false;
    const size = `${pbody.clientWidth}x${pbody.clientHeight}`;
    if (size !== lastSize) { lastSize = size; view.resize(); }
    view.layout({ image, chips });
  }
  let lastAg = -1;
  function drive(ev) {
    if (dirty || S.ag !== lastAg) { lastAg = S.ag; layoutWeb(); layoutView(); }
    view.set({ evaluation: ev, reveal: S.reveal, heat: S.heat, flow: S.flow, selected: S.focus > 0 ? 1 : -1, focus: S.focus });
    if (view.render()) draw();
  }
  function draw() {
    const c = view.canvas;
    if (mirror.width !== c.width || mirror.height !== c.height) { mirror.width = c.width; mirror.height = c.height; }
    mctx.clearRect(0, 0, mirror.width, mirror.height);
    mctx.drawImage(c, 0, 0);
  }

  // The page copy keeps the CSS size of the panel and shrinks with transform: scale().
  function layoutWeb() {
    const pw = attrPanel.offsetWidth;
    const ph = attrPanel.offsetHeight;
    const aw = web.clientWidth;
    const stackH = stack.clientHeight;
    if (!(pw && ph && aw && stackH)) return;
    const chrome = q('.at-btop').offsetHeight + 2;
    let s, h;
    let top = '';
    if (mobile.matches) {
      h = Math.min(stackH * 0.72, chrome + ph * (aw / pw));
      s = Math.min(aw / pw, (h - chrome) / ph);
    } else {
      // The browser window fits its page, at most a little taller than the scaled app, and sits a little lower.
      const appH = stackH * APP_SCALE;
      s = Math.min(aw / pw, (appH + 4 - chrome) / ph);
      h = chrome + ph * s;
      top = `${(stackH - h) / 2 + 24}px`;
    }
    web.style.height = `${h}px`;
    web.style.top = top;
    clone.style.width = `${pw}px`;
    clone.style.height = `${ph}px`;
    clone.style.transform = `scale(${s})`;
    clone.style.left = `${(aw - pw * s) / 2}px`;
    clone.style.top = '0px';
  }

  // ---- Timeline ----
  const tl = gsap.timeline({ paused: true, onUpdate: apply });
  const dur = (a, b) => (b - a) * D;

  // 1. The window moves into place (the approach), as in demo 2.
  tl.fromTo(app,
    { opacity: 0, y: 60, scale: 0.94, rotationX: 10, transformPerspective: 1600, transformOrigin: '50% 0%' },
    { opacity: 1, y: 0, scale: 1, rotationX: 0, duration: A, ease: 'expo.out' }, 0);

  // 2. The question types into the Agent input, then goes into the transcript.
  tl.fromTo(S, { qc: 0 }, { qc: QUESTION.length, duration: dur(F.q0, F.q1), ease: 'none' }, P(F.q0));
  tl.fromTo(S, { send: 0 }, { send: 1, duration: dur(F.q1, F.send), ease: 'power2.out' }, P(F.q1));

  // 3. The plan: four steps.
  tl.fromTo(S, { plan: 0 }, { plan: steps.length, duration: dur(F.plan0, F.plan1), ease: 'none' }, P(F.plan0));

  // 4. The Code panel opens over the Image panel, and the files stream in.
  tl.fromTo(codePanel, { xPercent: 100 }, { xPercent: 0, duration: dur(F.codeOpen, F.code0), ease: 'power3.out' }, P(F.codeOpen));
  tl.fromTo(S, { code: 0 }, { code: 1, duration: dur(F.code0, F.code1), ease: 'none' }, P(F.code0));

  // 5. The Word Attribution panel opens. Chips, the image, then the evaluations.
  tl.fromTo(attrPanel, { yPercent: 100 }, { yPercent: 0, duration: dur(F.attr0, F.chips0), ease: 'power3.out' }, P(F.attr0));
  tl.fromTo(S, { ag: 38 }, { ag: 26, duration: dur(F.attr0, F.chips0), ease: 'power2.inOut' }, P(F.attr0));
  tl.fromTo(S, { chips: 0 }, { chips: 7.5, duration: dur(F.chips0, F.chips1), ease: 'none' }, P(F.chips0));
  tl.fromTo(S, { reveal: 0 }, { reveal: 1, duration: dur(F.reveal0, F.reveal1), ease: 'power1.inOut' }, P(F.reveal0));
  tl.fromTo(S, { ev: 1 }, { ev: 51, duration: dur(F.ev0, F.ev1), ease: 'none' }, P(F.ev0));
  tl.fromTo(S, { heat: 0 }, { heat: 1, duration: dur(F.ev0, F.ev1) * 0.4, ease: 'none' }, P(F.ev0));
  tl.fromTo(S, { flow: 0 }, { flow: 1, duration: dur(F.ev0, F.ev1), ease: 'none' }, P(F.ev0));

  // 6. The scroll selects coral.
  tl.fromTo(S, { focus: 0 }, { focus: 1, duration: dur(F.sel0, F.sel1), ease: 'power2.inOut' }, P(F.sel0));

  // 7. Caliper Web opens beside the app.
  tl.fromTo(S, { web: 0 }, { web: 1, duration: dur(F.web0, F.web1), ease: 'power2.inOut' }, P(F.web0));
  tl.set({}, {}, T); // hold the last state to the end

  // ---- Scroll driver (the same as demo 2) ----
  const media = window.matchMedia('(prefers-reduced-motion: reduce)');
  let reduced = media.matches;
  let visible = false;
  let force = true;
  let raf = 0;
  let stickTop = 0;
  let lastP = -1;
  const JUMP = 0.2;

  function layout() {
    stickTop = parseFloat(getComputedStyle(stage).top) || 0;
    lh = parseFloat(getComputedStyle(viewEl).lineHeight) || lh;
    viewH = viewEl.clientHeight;
    layoutWeb();
    dirty = true;
  }
  function frame() {
    raf = 0;
    if (reduced) return;
    if (!visible && !force) return;
    const r = section.getBoundingClientRect();
    const range = section.offsetHeight - stage.offsetHeight;
    const approach = clamp01((window.innerHeight - r.top) / (window.innerHeight - stickTop));
    const pinned = range > 0 ? clamp01((stickTop - r.top) / range) : 1;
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
  }
  const request = () => { if (!raf) raf = requestAnimationFrame(frame); };
  function settle() {
    force = true;
    request();
  }
  function motion() {
    reduced = media.matches;
    gsap.killTweensOf(tl);
    if (reduced) { tl.progress(1); apply(); } else settle();
  }
  function refresh() {
    layout();
    if (reduced) { tl.progress(1); apply(); } else settle();
  }

  new IntersectionObserver((entries) => {
    const now = entries[entries.length - 1].isIntersecting;
    if (now !== visible) { visible = now; request(); }
  }, { rootMargin: '100% 0px' }).observe(section);

  window.addEventListener('scroll', request, { passive: true });
  window.addEventListener('resize', () => { layout(); if (reduced) { apply(); } else settle(); });
  if (media.addEventListener) media.addEventListener('change', motion); else media.addListener(motion);
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => { layout(); motion(); });

  // ---- Lazy data, as in demo 1: after load, when idle, when the section is within one screen ----
  let wantData = false;
  let loading = false;
  const fail = () => section.classList.add('is-static');

  async function fetchText(url) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`${r.status} ${url}`);
    return r.text();
  }
  async function loadView() {
    const mod = await import(VIEW_URL);
    const d = await mod.loadAttribution(DATA_URL);
    section.style.setProperty('--at-atlas', `url("${new URL(d.bundle.frames.file, DATA_URL).href}")`);
    data = d;
    view = mod.createAttributionView(pbody, d);
    mod.WORD_COLORS.forEach((c, i) => {
      for (const root of [attrPanel, clonePanel]) {
        const chip = root.querySelector(`.at-chip[data-w="${i}"]`);
        if (chip) chip.style.setProperty('--c', c);
      }
    });
  }
  async function loadPiece() {
    const base = new URL('piece/', DATA_URL);
    const manifest = JSON.parse(await fetchText(new URL('manifest.json', base)));
    const list = await Promise.all(manifest.files.map(async (f) => ({ ...f, text: await fetchText(new URL(f.path, base)) })));
    list.forEach(prepareFile);
    files = list;
    buildPieceUi();
  }
  function load() {
    if (loading || !wantData || document.readyState !== 'complete') return;
    loading = true;
    const idle = window.requestIdleCallback || ((f) => setTimeout(f, 1));
    idle(async () => {
      let ok = true;
      try { await loadView(); } catch (e) { ok = false; }
      try { await loadPiece(); } catch (e) { ok = false; }
      if (!ok) fail();
      section.dataset.attribData = ok ? 'ready' : 'error';
      layout();
      if (reduced) { tl.progress(1); apply(); } else settle();
    }, { timeout: 1500 });
  }
  window.addEventListener('load', load);
  new IntersectionObserver((entries) => {
    if (entries.some((e) => e.isIntersecting)) { wantData = true; load(); }
  }, { rootMargin: '100% 0px' }).observe(section);

  layout();
  apply();
  motion();
}
