// Word Attribution section (demo 3). One paused GSAP timeline, set by the scroll position.
// The Agent answers the prompt question, the Word Attribution 3D layer view opens over the reef image, and the
// scroll selects every word in prompt order. The Three.js view (attribution-view.js) loads lazily like demo 1.
const gsap = window.gsap;
const section = document.querySelector('[data-attrib-scroll]');

if (gsap && section) {
  const DATA_URL = new URL('assets/attribution/', document.baseURI);
  const VIEW_URL = './attribution-view.js?v=202611300735';
  const DEFAULT_WORDS = ['a', 'coral', 'reef', 'underwater', 'photograph', 'soft', 'light'];

  const q = (s, r = section) => r.querySelector(s);
  const clamp01 = (v) => Math.min(1, Math.max(0, v));
  const ease01 = (v) => { const x = clamp01(v); return x * x * (3 - 2 * x); };
  const headPin = q('[data-attrib-head]');
  const stage = q('.at-stage');
  const stack = q('.at-stack');
  const appWrap = q('.at-appwrap');
  const app = q('.at-app');
  const imgPanel = q('.at-p-image');
  const attrPanel = q('[data-at-attr]');
  const stage3d = q('[data-at-stage3d]');
  const user = q('[data-at-user]');
  const typed = q('[data-at-typed]');
  const steps = [...section.querySelectorAll('[data-at-step]')];
  const evEls = [...section.querySelectorAll('[data-at-ev]')];
  const tsEls = [...section.querySelectorAll('[data-at-ts]')];
  const selEls = [...section.querySelectorAll('[data-at-sel]')];
  const QUESTION = user.textContent.trim();
  app.style.transformOrigin = '50% 0%';

  // Timeline spans the pinned range in abstract seconds; approach is driven directly from scroll.
  const D = 9;
  const P = (x) => x * D;
  // Beat fractions of the pinned range (f in [0, 1]).
  const F = {
    q0: 0.00, q1: 0.09, send: 0.11,
    plan0: 0.12, plan1: 0.23,
    attr0: 0.24, attr1: 0.29,
    ev0: 0.29, ev1: 0.54,
    asm0: 0.29, asm1: 0.45,
    cam0: 0.29, cam1: 0.96,
    // Word selection: every word in prompt order, each a short crossfade then a hold.
    w0: 0.56, wStep: 0.058, wFade: 0.02,
  };
  const WORDS = 7;
  const wIn = (i) => F.w0 + i * F.wStep;
  const mobile = window.matchMedia('(max-width: 760px)');
  const media = window.matchMedia('(prefers-reduced-motion: reduce)');
  let reduced = media.matches;

  function wordBucketAt(pf) {
    if (pf < F.attr0) return -2;
    if (pf < F.w0) return -1;
    return Math.min(WORDS - 1, Math.floor((pf - F.w0) / F.wStep));
  }

  // Values that the timeline drives. apply() turns them into DOM and 3D view writes.
  const S = {
    qc: 0, send: 0, plan: 0, ag: 46,
    reveal: 0, ev: 1, assemble: 0, az: -14, el: 33,
    focus: 0, w: [0, 0, 0, 0, 0, 0, 0],
  };

  // Click-selection override blended smoothly over scroll selection.
  let userSel = -1;
  let userBucket = -2;
  let userScrollY = 0;
  const C = { blend: 0, w0: 0, w1: 0, w2: 0, w3: 0, w4: 0, w5: 0, w6: 0 };

  // ---- Data and 3D view ----
  let view = null;
  let data = null;

  const wordName = (i) => {
    const w = data && Array.isArray(data.words) ? data.words[i] : null;
    if (typeof w === 'string') return w;
    if (w && typeof w.text === 'string') return w.text;
    return DEFAULT_WORDS[i] || '';
  };

  // ---- DOM writes ----
  const last = {};
  function put(key, value, write) {
    if (last[key] === value) return;
    last[key] = value;
    write(value);
  }

  let stackW = 0;
  let stackH = 0;
  let appW = 0;
  let dirty = true;
  let lastAg = -1;
  function drive(ev, effFocus, weights) {
    if (dirty || (mobile.matches && S.ag !== lastAg)) {
      dirty = false;
      lastAg = S.ag;
      view.resize();
    }
    view.set({
      evaluation: ev,
      reveal: S.reveal,
      assemble: S.assemble,
      az: S.az,
      el: S.el,
      focus: effFocus,
      weights,
    });
    view.render();
  }

  function apply() {
    const pf = tl.time() / D;
    // Question: types into the input, then moves into the transcript.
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
    // Focused panel header accent and occluded base image panel visibility.
    const panelFocus = pf < F.attr0 ? 'agent' : 'attr';
    put('focus', panelFocus, (v) => { app.dataset.focus = v; });
    const imgHidden = pf >= F.attr1;
    put('imghid', imgHidden, (h) => { if (imgPanel) imgPanel.style.visibility = h ? 'hidden' : ''; });

    // Word Attribution state: blend scroll selection with click selection override.
    const baseFocus = reduced ? 1 : S.focus;
    const baseW = reduced ? [0, 1, 0, 0, 0, 0, 0] : S.w;
    const b = clamp01(C.blend);
    const effFocus = baseFocus + (1 - baseFocus) * b;
    const weights = [0, 1, 2, 3, 4, 5, 6].map((i) => baseW[i] + (C[`w${i}`] - baseW[i]) * b);
    let selIdx = 1;
    let selMax = 0;
    for (let i = 0; i < weights.length; i += 1) {
      if (weights[i] > selMax) { selMax = weights[i]; selIdx = i; }
    }
    const selWord = wordName(selIdx);
    put('sel', selWord, (word) => {
      selEls.forEach((e) => { e.textContent = `Selected: ${word}`; });
    });
    put('focusv', effFocus.toFixed(3), () => section.style.setProperty('--at-focus', effFocus));
    put('ag', S.ag.toFixed(2), () => app.style.setProperty('--at-ag', S.ag));

    const ev = Math.max(1, Math.min(51, Math.round(S.ev)));
    if (data) {
      const rec = data.bundle.evaluations[ev - 1];
      put('ev', ev, () => {
        evEls.forEach((e) => { e.textContent = `Evaluation ${ev} of ${data.count}`; });
        tsEls.forEach((e) => { e.textContent = `Timestep ${rec.timestep}`; });
      });
    }

    if (view) drive(ev, effFocus, weights);
  }

  let viewRaf = 0;
  const requestView = () => {
    if (viewRaf) return;
    viewRaf = requestAnimationFrame(() => {
      viewRaf = 0;
      apply();
    });
  };

  function handleSelect(idx) {
    const next = (typeof idx === 'number' && idx >= 0 && idx < WORDS) ? idx : -1;
    const stageH = stage.offsetHeight;
    const curPinned = reduced
      ? 1
      : clamp01((stickTop - (section.getBoundingClientRect().top + stageH)) / Math.max(1, section.offsetHeight - 2 * stageH));
    userSel = next;
    userBucket = wordBucketAt(curPinned);
    userScrollY = window.scrollY;
    if (view) view.setPinned(userSel);
    if (reduced) {
      gsap.killTweensOf(C);
      if (userSel >= 0) {
        C.blend = 1;
        for (let i = 0; i < WORDS; i += 1) C[`w${i}`] = i === userSel ? 1 : 0;
      } else {
        C.blend = 0;
      }
      apply();
    } else if (userSel >= 0) {
      if (C.blend < 0.001) {
        for (let i = 0; i < WORDS; i += 1) C[`w${i}`] = i === userSel ? 1 : 0;
      }
      const vars = { blend: 1, duration: 0.22, ease: 'power2.out', overwrite: true, onUpdate: apply };
      for (let i = 0; i < WORDS; i += 1) vars[`w${i}`] = i === userSel ? 1 : 0;
      gsap.to(C, vars);
    } else if (C.blend < 0.001) {
      gsap.killTweensOf(C);
      C.blend = 0;
      apply();
    } else {
      gsap.to(C, { blend: 0, duration: 0.22, ease: 'power2.out', overwrite: true, onUpdate: apply });
    }
  }

  // ---- Timeline ----
  const tl = gsap.timeline({ paused: true, onUpdate: apply });
  const dur = (a, b) => (b - a) * D;

  // 1. Question typing and send.
  tl.fromTo(S, { qc: 0 }, { qc: QUESTION.length, duration: dur(F.q0, F.q1), ease: 'none' }, P(F.q0));
  tl.fromTo(S, { send: 0 }, { send: 1, duration: dur(F.q1, F.send), ease: 'power2.out' }, P(F.q1));

  // 2. Plan steps 1 to 4.
  tl.fromTo(S, { plan: 0 }, { plan: steps.length, duration: dur(F.plan0, F.plan1), ease: 'none' }, P(F.plan0));

  // 3. Word Attribution panel opens.
  tl.fromTo(attrPanel, { yPercent: 100 }, { yPercent: 0, duration: dur(F.attr0, F.attr1), ease: 'power3.out' }, P(F.attr0));
  tl.fromTo(S, { ag: 46 }, { ag: 24, duration: dur(F.attr0, F.attr1), ease: 'power2.inOut' }, P(F.attr0));
  tl.fromTo(S, { reveal: 0 }, { reveal: 1, duration: dur(F.attr0, F.attr1), ease: 'power1.inOut' }, P(F.attr0));

  // 4. Beat 1: stack assembly, evaluations 1 to 51 (hold 0.54..0.57), and slow camera orbit (0.29..0.96).
  tl.fromTo(S, { ev: 1 }, { ev: 51, duration: dur(F.ev0, F.ev1), ease: 'none' }, P(F.ev0));
  tl.fromTo(S, { assemble: 0 }, { assemble: 1, duration: dur(F.asm0, F.asm1), ease: 'power2.out' }, P(F.asm0));
  tl.fromTo(S, { az: -14, el: 33 }, { az: -30, el: 27, duration: dur(F.cam0, F.cam1), ease: 'none' }, P(F.cam0));

  // 5. Beat 2: every word selected in prompt order, each with a crossfade and a hold.
  tl.fromTo(S, { focus: 0 }, { focus: 1, duration: dur(wIn(0), wIn(0) + F.wFade), ease: 'power2.inOut' }, P(wIn(0)));
  for (let i = 0; i < WORDS; i += 1) {
    tl.fromTo(S.w, { [i]: 0 }, { [i]: 1, duration: dur(wIn(i), wIn(i) + F.wFade), ease: 'power2.inOut', immediateRender: false }, P(wIn(i)));
    if (i + 1 < WORDS) {
      tl.fromTo(S.w, { [i]: 1 }, { [i]: 0, duration: dur(wIn(i + 1), wIn(i + 1) + F.wFade), ease: 'power2.inOut', immediateRender: false }, P(wIn(i + 1)));
    }
  }
  tl.set({}, {}, D);

  // ---- Scroll driver ----
  let visible = false;
  let force = true;
  let raf = 0;
  let stickTop = 0;
  let lastP = -1;
  const JUMP = 0.2;

  function layout() {
    stickTop = parseFloat(getComputedStyle(stage).top) || 0;
    stackW = stack.clientWidth;
    stackH = stack.clientHeight;
    appW = appWrap.offsetWidth;
    dirty = true;
  }
  function frame() {
    raf = 0;
    if (reduced) return;
    if (!visible && !force) return;
    const r = section.getBoundingClientRect();
    const stageH = stage.offsetHeight;
    const stageTop = r.top + stageH;
    const range = Math.max(1, section.offsetHeight - 2 * stageH);
    const approach = clamp01((window.innerHeight - stageTop) / Math.max(1, window.innerHeight - stickTop));
    const pinned = clamp01((stickTop - stageTop) / range);

    if (headPin) {
      const hOp = ease01((approach - 0.32) / 0.30);
      headPin.style.opacity = hOp > 0.0005 ? (hOp < 0.9995 ? hOp.toFixed(4) : '1') : '0';
    }

    // Direct scroll-coupled entrance over the receding #model panel.
    if (approach < 0.9995) {
      const eq = approach * approach * (3 - 2 * approach);
      const op = clamp01(approach / 0.12);
      app.style.opacity = op < 0.9995 ? op.toFixed(4) : '';
      app.style.transform = `scale(${(0.965 + 0.035 * eq).toFixed(4)})`;
      app.style.pointerEvents = op < 0.15 ? 'none' : '';
    } else {
      app.style.opacity = '';
      app.style.transform = '';
      app.style.pointerEvents = '';
    }

    // Release click selection when scroll crosses a word boundary.
    if (userSel >= 0) {
      const curBucket = wordBucketAt(pinned);
      if (Math.abs(window.scrollY - userScrollY) > 12 && curBucket !== userBucket) {
        if (curBucket === userSel) {
          userBucket = curBucket;
          userScrollY = window.scrollY;
        } else {
          userSel = -1;
          if (view) view.setPinned(-1);
          gsap.to(C, { blend: 0, duration: 0.22, ease: 'power2.out', overwrite: true, onUpdate: apply });
        }
      }
    }

    const p = pinned;
    if (force || Math.abs(p - tl.progress()) > JUMP) {
      force = false;
      lastP = p;
      gsap.killTweensOf(tl);
      tl.progress(p);
      apply();
    } else if (p !== lastP) {
      lastP = p;
      gsap.to(tl, { progress: p, duration: 0.4, ease: 'power3.out', overwrite: true });
    } else if (view) {
      view.render();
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
    gsap.killTweensOf(C);
    if (reduced) {
      app.style.opacity = '';
      app.style.transform = '';
      app.style.pointerEvents = '';
      if (headPin) headPin.style.opacity = '';
      if (userSel >= 0) {
        C.blend = 1;
        for (let i = 0; i < WORDS; i += 1) C[`w${i}`] = i === userSel ? 1 : 0;
      } else {
        C.blend = 0;
      }
      tl.progress(1);
      apply();
    } else {
      settle();
    }
  }

  new IntersectionObserver((entries) => {
    const now = entries[entries.length - 1].isIntersecting;
    if (now !== visible) {
      visible = now;
      if (!now) settle(); else request();
    }
  }, { rootMargin: '100% 0px' }).observe(section);

  if (typeof ResizeObserver !== 'undefined') {
    new ResizeObserver(() => {
      if (stack.clientWidth === stackW && stack.clientHeight === stackH && appWrap.offsetWidth === appW) return;
      layout();
      if (reduced) { apply(); } else if (visible) { apply(); } else { settle(); }
    }).observe(stack);
  }

  window.addEventListener('scroll', request, { passive: true });
  window.addEventListener('resize', () => { layout(); if (reduced) { apply(); } else settle(); });
  if (media.addEventListener) media.addEventListener('change', motion); else media.addListener(motion);
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => { layout(); motion(); });

  // ---- Lazy data, as in demo 1: after load, when idle, when the section is within one screen ----
  let wantData = false;
  let loading = false;
  const fail = () => section.classList.add('is-static');

  async function loadView() {
    const mod = await import(VIEW_URL);
    const d = await mod.loadAttribution(DATA_URL);
    section.style.setProperty('--at-atlas', `url("${new URL(d.bundle.frames.file, DATA_URL).href}")`);
    data = d;
    view = mod.createAttributionView(stage3d, d, {
      interactive: true,
      onRequest: requestView,
      onSelect: handleSelect,
    });
  }
  function load() {
    if (loading || !wantData || document.readyState !== 'complete') return;
    loading = true;
    const idle = window.requestIdleCallback || ((f) => setTimeout(f, 1));
    idle(async () => {
      let ok = true;
      try { await loadView(); } catch (e) { ok = false; }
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
