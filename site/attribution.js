// Word Attribution section (demo 3). One paused GSAP timeline, set by the scroll position.
// The Agent answers the prompt question, the Word Attribution 3D layer view opens over the reef image,
// and Caliper Web opens beside the app with the same live view. The Three.js view (attribution-view.js) loads lazily like demo 1.
const gsap = window.gsap;
const section = document.querySelector('[data-attrib-scroll]');

if (gsap && section) {
  const DATA_URL = new URL('assets/attribution/', document.baseURI);
  const VIEW_URL = './attribution-view.js?v=202611300210';
  const DEFAULT_WORDS = ['a', 'coral', 'reef', 'underwater', 'photograph', 'soft', 'light'];

  const q = (s, r = section) => r.querySelector(s);
  const clamp01 = (v) => Math.min(1, Math.max(0, v));
  const stage = q('.at-stage');
  const stack = q('.at-stack');
  const appWrap = q('.at-appwrap');
  const app = q('.at-app');
  const web = q('.at-web');
  const imgPanel = q('.at-p-image');
  const attrPanel = q('[data-at-attr]');
  const stage3d = q('[data-at-stage3d]');
  const mirrorStage = q('[data-at-mirror]');
  const user = q('[data-at-user]');
  const typed = q('[data-at-typed]');
  const steps = [...section.querySelectorAll('[data-at-step]')];
  const evEls = [...section.querySelectorAll('[data-at-ev]')];
  const tsEls = [...section.querySelectorAll('[data-at-ts]')];
  const selEls = [...section.querySelectorAll('[data-at-sel]')];
  const QUESTION = user.textContent.trim();

  // Timeline layout in abstract seconds. The approach takes the first A seconds, the pinned range the other D.
  const A = 1;
  const D = 9;
  const T = A + D;
  const P = (x) => A + x * D;
  // Beat fractions of the pinned range (f in [0, 1]).
  const F = {
    q0: 0.00, q1: 0.09, send: 0.11,
    plan0: 0.12, plan1: 0.23,
    attr0: 0.24, attr1: 0.29,
    ev0: 0.29, ev1: 0.54,
    asm0: 0.29, asm1: 0.45,
    cam0: 0.29, cam1: 0.96,
    w1In0: 0.57, w1In1: 0.60,
    w2In0: 0.64, w2In1: 0.67,
    w3In0: 0.71, w3In1: 0.74,
    w6In0: 0.78, w6In1: 0.81,
    web0: 0.86, web1: 0.96,
  };
  const mobile = window.matchMedia('(max-width: 760px)');
  const media = window.matchMedia('(prefers-reduced-motion: reduce)');
  let reduced = media.matches;

  // Values that the timeline drives. apply() turns them into DOM and 3D view writes.
  const S = {
    qc: 0, send: 0, plan: 0, ag: 46,
    reveal: 0, ev: 1, assemble: 0, az: -14, el: 33,
    focus: 0, w1: 0, w2: 0, w3: 0, w6: 0,
    web: 0,
  };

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
  let lastWebVis = false;

  function drive(ev, weights, webVis) {
    const webShown = webVis && !lastWebVis;
    lastWebVis = webVis;
    if (dirty || (mobile.matches && S.ag !== lastAg) || webShown) {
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
      focus: S.focus,
      weights,
    });
    view.render();
  }

  function apply() {
    const pf = (tl.time() - A) / D;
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

    // Word Attribution state, synced across App and Caliper Web.
    const weights = reduced
      ? [0, 1, 0, 0, 0, 0, 0]
      : [0, S.w1, S.w2, S.w3, 0, 0, S.w6];
    let selIdx = 1;
    let selMax = 0;
    for (let i = 0; i < weights.length; i += 1) {
      if (weights[i] > selMax) { selMax = weights[i]; selIdx = i; }
    }
    const selWord = wordName(selIdx);
    put('sel', selWord, (word) => {
      selEls.forEach((e) => { e.textContent = `Selected: ${word}`; });
    });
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

    // Caliper Web: App glides flush-left on desktop while native-scale Caliper Web slides in beside it.
    const isMob = mobile.matches;
    const w = S.web;
    const webVis = w > 0.002;
    put('web', `${w.toFixed(4)}:${isMob}:${stackW}:${appW}`, () => {
      if (isMob) {
        appWrap.style.transform = '';
        web.style.transform = `translate3d(0, ${((1 - w) * 105).toFixed(2)}%, 0)`;
      } else {
        if (w > 0 && stackW && appW) {
          const targetScale = stackW >= 1240 ? 0.90 : 0.88;
          const scale = 1 - (1 - targetScale) * w;
          const dx1 = -stackW / 2 + (appW * targetScale) / 2;
          const tx = -appW / 2 + dx1 * w;
          appWrap.style.transform = `translate3d(${tx.toFixed(2)}px, 0, 0) scale(${scale.toFixed(4)})`;
        } else {
          appWrap.style.transform = '';
        }
        web.style.transform = `translate3d(${((1 - w) * 55).toFixed(2)}%, -50%, 0)`;
      }
      web.style.opacity = Math.min(1, w * 3).toFixed(3);
      web.style.visibility = webVis ? 'visible' : 'hidden';
    });

    if (view) drive(ev, weights, webVis);
  }

  // ---- Timeline ----
  const tl = gsap.timeline({ paused: true, onUpdate: apply });
  const dur = (a, b) => (b - a) * D;

  // 1. Approach (before pin).
  tl.fromTo(app,
    { opacity: 0, y: 60, scale: 0.94, rotationX: 10, transformPerspective: 1600, transformOrigin: '50% 0%' },
    { opacity: 1, y: 0, scale: 1, rotationX: 0, duration: A, ease: 'expo.out' }, 0);

  // 2. Question typing and send.
  tl.fromTo(S, { qc: 0 }, { qc: QUESTION.length, duration: dur(F.q0, F.q1), ease: 'none' }, P(F.q0));
  tl.fromTo(S, { send: 0 }, { send: 1, duration: dur(F.q1, F.send), ease: 'power2.out' }, P(F.q1));

  // 3. Plan steps 1 to 4.
  tl.fromTo(S, { plan: 0 }, { plan: steps.length, duration: dur(F.plan0, F.plan1), ease: 'none' }, P(F.plan0));

  // 4. Word Attribution panel opens.
  tl.fromTo(attrPanel, { yPercent: 100 }, { yPercent: 0, duration: dur(F.attr0, F.attr1), ease: 'power3.out' }, P(F.attr0));
  tl.fromTo(S, { ag: 46 }, { ag: 24, duration: dur(F.attr0, F.attr1), ease: 'power2.inOut' }, P(F.attr0));
  tl.fromTo(S, { reveal: 0 }, { reveal: 1, duration: dur(F.attr0, F.attr1), ease: 'power1.inOut' }, P(F.attr0));

  // 5. Beat 1: stack assembly, evaluations 1 to 51 (hold 0.54..0.57), and slow camera orbit (0.29..0.96).
  tl.fromTo(S, { ev: 1 }, { ev: 51, duration: dur(F.ev0, F.ev1), ease: 'none' }, P(F.ev0));
  tl.fromTo(S, { assemble: 0 }, { assemble: 1, duration: dur(F.asm0, F.asm1), ease: 'power2.out' }, P(F.asm0));
  tl.fromTo(S, { az: -14, el: 33 }, { az: -30, el: 27, duration: dur(F.cam0, F.cam1), ease: 'none' }, P(F.cam0));

  // 6. Beat 2: sequential word selection (coral -> reef -> underwater -> light), each with transition + hold.
  tl.fromTo(S, { focus: 0 }, { focus: 1, duration: dur(F.w1In0, F.w1In1), ease: 'power2.inOut' }, P(F.w1In0));
  tl.fromTo(S, { w1: 0 }, { w1: 1, duration: dur(F.w1In0, F.w1In1), ease: 'power2.inOut', immediateRender: false }, P(F.w1In0));
  tl.fromTo(S, { w1: 1 }, { w1: 0, duration: dur(F.w2In0, F.w2In1), ease: 'power2.inOut', immediateRender: false }, P(F.w2In0));
  tl.fromTo(S, { w2: 0 }, { w2: 1, duration: dur(F.w2In0, F.w2In1), ease: 'power2.inOut', immediateRender: false }, P(F.w2In0));
  tl.fromTo(S, { w2: 1 }, { w2: 0, duration: dur(F.w3In0, F.w3In1), ease: 'power2.inOut', immediateRender: false }, P(F.w3In0));
  tl.fromTo(S, { w3: 0 }, { w3: 1, duration: dur(F.w3In0, F.w3In1), ease: 'power2.inOut', immediateRender: false }, P(F.w3In0));
  tl.fromTo(S, { w3: 1 }, { w3: 0, duration: dur(F.w6In0, F.w6In1), ease: 'power2.inOut', immediateRender: false }, P(F.w6In0));
  tl.fromTo(S, { w6: 0 }, { w6: 1, duration: dur(F.w6In0, F.w6In1), ease: 'power2.inOut', immediateRender: false }, P(F.w6In0));

  // 7. Beat 3: Caliper Web window opens beside the app (hold 0.96..1.00).
  tl.fromTo(S, { web: 0 }, { web: 1, duration: dur(F.web0, F.web1), ease: 'power2.inOut' }, P(F.web0));
  tl.set({}, {}, T);

  // ---- Scroll driver (the same as demo 2) ----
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

  new IntersectionObserver((entries) => {
    const now = entries[entries.length - 1].isIntersecting;
    if (now !== visible) { visible = now; request(); }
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
    view = mod.createAttributionView(stage3d, d);
    if (mirrorStage) view.attachMirror(mirrorStage);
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
