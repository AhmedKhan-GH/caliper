// Native Workspace section (demo 3). One scroll-driven master progress feeds Parts 1 & 2
// (generate.py: Agent Log + 3D Word Attribution) through a paused GSAP timeline, then
// transitions the same window in place into Part 3 (finetune.py: Fine-Tune and Fork).
// Both heavy data bundles (attribution-view.js and assets/finetune/) load lazily when
// #attribution nears the viewport.
import { QUESTION, COMMIT_AT, mountAgentLog } from './attribution-log.js?v=202611302030';
import { mountFinetune, FINETUNE_BEATS } from './finetune.js?v=202611302300';

const gsap = window.gsap;
const section = document.querySelector('[data-attrib-scroll]');

if (gsap && section) {
  const DATA_URL = new URL('assets/attribution/', document.baseURI);
  const VIEW_URL = './attribution-view.js?v=202611300735';
  const FINETUNE_DATA_URL = new URL('assets/finetune/', document.baseURI);
  const DEFAULT_WORDS = ['a', 'coral', 'reef', 'underwater', 'photograph', 'soft', 'light'];

  const q = (s, r = section) => r.querySelector(s);
  const clamp01 = (v) => Math.min(1, Math.max(0, v));
  const ease01 = (v) => { const x = clamp01(v); return x * x * (3 - 2 * x); };
  const headPin = q('[data-attrib-head]');
  const stage = q('.at-stage');
  const stack = q('.at-stack');
  const appWrap = q('.at-appwrap');
  const app = q('.at-app');
  const bodyEl = q('.at-body');
  const dockEl = q('.at-dock');
  const agentEl = q('[data-at-agent]') || q('.at-agent');
  const winNameEl = q('[data-at-winname]');
  const appTabEl = q('[data-at-apptab]');
  const liveEl = q('[data-at-live]');
  const ftWrap = q('[data-ft-wrap]');
  const ftRoot = q('[data-ft-root]');
  const imgPanel = q('.at-p-image');
  const attrPanel = q('[data-at-attr]');
  const stage3d = q('[data-at-stage3d]');
  const chatEl = q('[data-at-chat]') || q('.at-chat');
  const agStateEl = q('[data-at-agstate]');
  const userEl = q('[data-at-user]');
  const inputBox = q('[data-at-inputbox]') || q('.at-input');
  const typed = q('[data-at-typed]');
  const caret = q('[data-at-caret]') || q('.at-caret');
  const evEls = [...section.querySelectorAll('[data-at-ev]')];
  const tsEls = [...section.querySelectorAll('[data-at-ts]')];
  const selEls = [...section.querySelectorAll('[data-at-sel]')];
  const promptText = QUESTION || (userEl ? userEl.textContent.trim() : '');
  app.style.transformOrigin = '50% 0%';

  // Master pinned fractions across the 1240vh pin:
  // [0.000, 0.505]: Parts 1 & 2 (generate.py, ~626vh matching the original 640vh)
  // [0.505, 0.516]: Hold on final selected word ("light")
  // [0.516, 0.540]: In-place window transition into finetune.py
  // [0.540, 1.000]: Part 3 (Fine-Tune and Fork, u in [0, 1])
  const P1_END = 0.505;
  const FT_SWAP0 = 0.516;
  const FT_SWAP_MID = 0.528;
  const FT_SWAP1 = 0.540;

  // Timeline spans Parts 1 & 2 in abstract seconds; master progress M.p drives both parts.
  const D = 12;
  const P = (x) => x * D;
  const commitFrac = typeof COMMIT_AT === 'number' ? clamp01(COMMIT_AT) : 0.92;
  const log0 = 0.058;
  const log1 = 0.430;
  const commitPf = log0 + commitFrac * (log1 - log0);
  const swap0 = Math.min(log1 - 0.022, commitPf + 0.002);
  const swap1 = Math.min(log1, swap0 + 0.022);
  // Beat fractions of the pinned range (f in [0, 1]).
  const F = {
    q0: 0.00, q1: 0.045, send: 0.058,
    log0, log1,
    swap0, swap1,
    hand0: swap1 - 0.006, hand1: 0.498,
    asm0: 0.498, asm1: 0.610,
    ev0: 0.505, ev1: 0.680,
    cam0: 0.498, cam1: 0.965,
    // Word selection: every word in prompt order, each a short crossfade then a hold.
    w0: 0.690, wStep: 0.043, wFade: 0.016,
  };
  const WORDS = 7;
  const wIn = (i) => F.w0 + i * F.wStep;
  const mobile = window.matchMedia('(max-width: 760px)');
  const media = window.matchMedia('(prefers-reduced-motion: reduce)');
  let reduced = media.matches;

  function wordBucketAt(pf) {
    if (pf < F.swap0) return -2;
    if (pf < F.w0) return -1;
    return Math.min(WORDS - 1, Math.floor((pf - F.w0) / F.wStep));
  }

  // Values that the timeline drives. apply() turns them into DOM, log, and 3D view writes.
  const S = {
    qc: 0,
    send: 0,
    log: 0,
    agW: 64,
    agH: 62,
    sidebar: 0,
    attrOp: 0,
    reveal: 0,
    ev: 1,
    assemble: 0,
    az: -14,
    el: 33,
    focus: 0,
    w: [0, 0, 0, 0, 0, 0, 0],
  };

  // Click-selection override blended smoothly over scroll selection.
  let userSel = -1;
  let userBucket = -2;
  let userScrollY = 0;
  const C = { blend: 0, w0: 0, w1: 0, w2: 0, w3: 0, w4: 0, w5: 0, w6: 0 };

  // Master smoothed scroll progress across the full 1240vh pin.
  const M = { p: 0 };
  let lastP1 = -1;
  let isFtCovering = false;

  // ---- Data, Agent log, 3D view, and Part 3 controller ----
  let view = null;
  let data = null;
  const ftCtrl = ftRoot ? mountFinetune(ftRoot) : null;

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
  let logDirty = true;
  let lastViewAgW = '';
  let lastViewAgH = '';
  let lastLogAgW = '';
  let lastLogAgH = '';

  let viewRaf = 0;
  const requestView = () => {
    if (viewRaf) return;
    viewRaf = requestAnimationFrame(() => {
      viewRaf = 0;
      apply();
    });
  };

  const logCtrl = chatEl
    ? mountAgentLog(chatEl, {
      agStateEl,
      onLayout: () => {
        dirty = true;
        requestView();
      },
    })
    : null;

  function drive(ev, effFocus, weights, agWKey, agHKey) {
    if (dirty || agWKey !== lastViewAgW || agHKey !== lastViewAgH) {
      dirty = false;
      lastViewAgW = agWKey;
      lastViewAgH = agHKey;
      view.resize();
    }
    view.set({
      evaluation: ev,
      reveal: reduced ? 1 : S.reveal,
      assemble: reduced ? 1 : S.assemble,
      az: S.az,
      el: S.el,
      focus: effFocus,
      weights,
    });
    view.render();
  }

  function apply() {
    const pf = tl.time() / D;
    // Question: types into the input, then sends into the transcript.
    const nq = Math.round(S.qc);
    const sent = reduced || S.send > 0;
    put('typed', sent ? '' : nq, () => {
      if (typed) typed.textContent = sent ? '' : promptText.slice(0, nq);
    });
    put('inputState', sent ? 'idle' : 'active', (st) => {
      if (inputBox) {
        inputBox.classList.toggle('is-active', st === 'active');
        inputBox.classList.toggle('is-idle', st === 'idle');
      }
      if (caret) caret.style.opacity = st === 'active' ? '1' : '0';
    });

    // Agent/dock proportions (desktop width %, mobile height %) must be written before layout reads.
    const agW = reduced ? 34 : S.agW;
    const agH = reduced ? 31 : S.agH;
    const agWKey = agW.toFixed(2);
    const agHKey = agH.toFixed(2);
    put('agW', agWKey, (v) => app.style.setProperty('--at-ag-w', v));
    put('agH', agHKey, (v) => app.style.setProperty('--at-ag-h', v));

    // Focused panel header accent and in-place replacement of Image by Word Attribution.
    const panelFocus = (!reduced && pf < F.swap0) ? 'agent' : 'attr';
    put('focus', panelFocus, (v) => { app.dataset.focus = v; });

    const attrOp = reduced ? 1 : clamp01(S.attrOp);
    put('attrop', attrOp.toFixed(3), () => {
      if (attrPanel) {
        attrPanel.style.opacity = attrOp < 0.9995 ? attrOp.toFixed(3) : '';
        attrPanel.style.pointerEvents = attrOp > 0.5 ? '' : 'none';
      }
    });
    const imgHidden = reduced || attrOp >= 0.9995;
    put('imghid', imgHidden, (h) => {
      if (imgPanel) imgPanel.style.visibility = h ? 'hidden' : '';
    });

    // Stream full agent log and keep scrollbar synced during handover resizing.
    if (logCtrl) {
      const needLogLayout = logDirty || agWKey !== lastLogAgW || agHKey !== lastLogAgH;
      logCtrl.update({
        sent: reduced ? 1 : S.send,
        logProgress: reduced ? 1 : S.log,
        sidebarBlend: reduced ? 1 : S.sidebar,
        reduced,
      });
      if (needLogLayout) {
        logDirty = false;
        lastLogAgW = agWKey;
        lastLogAgH = agHKey;
        logCtrl.layout();
      }
    }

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

    const ev = Math.max(1, Math.min(51, Math.round(S.ev)));
    if (data) {
      const rec = data.bundle.evaluations[ev - 1];
      put('ev', ev, () => {
        evEls.forEach((e) => { e.textContent = `Evaluation ${ev} of ${data.count}`; });
        tsEls.forEach((e) => { e.textContent = `Timestep ${rec.timestep}`; });
      });
    }

    // In-place handoff into Part 3 (finetune.py): fade generate.py panels out to #181715 ground,
    // switch window title and tab at FT_SWAP_MID, then fade finetune.py panels in cleanly.
    const mp = reduced ? 1 : clamp01(M.p);
    const p12Op = reduced ? 1 : (1 - ease01((mp - FT_SWAP0) / (FT_SWAP_MID - FT_SWAP0)));
    const ftOp = reduced ? 1 : ease01((mp - FT_SWAP_MID) / (FT_SWAP1 - FT_SWAP_MID));
    const u = reduced ? 1 : clamp01((mp - FT_SWAP1) / (1 - FT_SWAP1));
    const ftVisible = reduced || ftOp > 0.001;
    const p12Hidden = !reduced && p12Op <= 0.001;
    const ftChrome = !reduced && mp >= FT_SWAP_MID;
    isFtCovering = p12Hidden;

    put('winName', ftChrome ? 'Caliper - finetune.py' : 'Caliper - generate.py', (v) => {
      if (winNameEl) winNameEl.textContent = v;
    });
    put('appTab', ftChrome ? 'finetune.py' : 'generate.py', (v) => {
      if (appTabEl) appTabEl.textContent = v;
    });
    const liveText = (ftChrome && u >= FINETUNE_BEATS.resultStart) ? 'exited' : '◆ live';
    put('liveText', liveText, (v) => {
      if (liveEl) liveEl.textContent = v;
    });

    put('ftHidden', !ftVisible, (h) => {
      if (ftWrap) ftWrap.hidden = h;
    });
    const ftOpStr = (!reduced && ftOp > 0.001 && ftOp < 0.999) ? ftOp.toFixed(3) : '';
    put('ftOp', ftOpStr, (v) => {
      if (ftWrap) ftWrap.style.opacity = v;
    });
    const ftPtr = reduced ? 'auto' : (ftOp > 0.5 ? 'auto' : 'none');
    put('ftPtr', ftPtr, (v) => {
      if (ftWrap) ftWrap.style.pointerEvents = v;
    });

    const p12OpStr = (!reduced && p12Op > 0.001 && p12Op < 0.999) ? p12Op.toFixed(3) : '';
    put('part12Op', p12OpStr, (v) => {
      if (bodyEl) bodyEl.style.opacity = v;
    });
    put('part12Cover', p12Hidden, (c) => {
      const vis = c ? 'hidden' : '';
      if (bodyEl) bodyEl.style.visibility = vis;
      if (dockEl) dockEl.style.visibility = vis;
      if (agentEl) agentEl.style.visibility = vis;
    });
    const part12Ptr = (!reduced && p12Op < 0.5) ? 'none' : '';
    put('part12Ptr', part12Ptr, (v) => {
      if (dockEl) dockEl.style.pointerEvents = v;
      if (agentEl) agentEl.style.pointerEvents = v;
    });

    if (view && !p12Hidden) drive(ev, effFocus, weights, agWKey, agHKey);
    if (ftCtrl) {
      ftCtrl.setProgress(ftVisible ? u : 0, { reduced, active: ftVisible });
    }
  }

  function sync() {
    const mp = reduced ? 1 : clamp01(M.p);
    const p1 = reduced ? 1 : clamp01(mp / P1_END);
    if (p1 !== lastP1) {
      lastP1 = p1;
      tl.progress(p1);
    }
    apply();
  }

  function handleSelect(idx) {
    const next = (typeof idx === 'number' && idx >= 0 && idx < WORDS) ? idx : -1;
    const stageH = stage.offsetHeight;
    const curPinned = reduced
      ? 1
      : clamp01((stickTop - (section.getBoundingClientRect().top + stageH)) / Math.max(1, section.offsetHeight - 2 * stageH));
    userSel = next;
    userBucket = wordBucketAt(reduced ? 1 : clamp01(curPinned / P1_END));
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
  const tl = gsap.timeline({ paused: true });
  const dur = (a, b) => (b - a) * D;

  // 1. Question typing and send.
  tl.fromTo(S, { qc: 0 }, { qc: promptText.length, duration: dur(F.q0, F.q1), ease: 'none' }, P(F.q0));
  tl.fromTo(S, { send: 0 }, { send: 1, duration: dur(F.q1, F.send), ease: 'power2.out' }, P(F.q1));

  // 2. Full agent tool log streaming through preview.commit, program.status, and final summary.
  tl.fromTo(S, { log: 0 }, { log: 1, duration: dur(F.log0, F.log1), ease: 'none' }, P(F.log0));

  // 3. After preview.commit: Word Attribution replaces Image in place inside the small side panel.
  tl.fromTo(S, { attrOp: 0 }, { attrOp: 1, duration: dur(F.swap0, F.swap1), ease: 'power2.inOut' }, P(F.swap0));
  tl.fromTo(S, { reveal: 0 }, { reveal: 1, duration: dur(F.swap0, F.swap1), ease: 'power1.inOut' }, P(F.swap0));

  // 4. Smooth scroll-driven handover: instrument grows into main area, agent narrows to summary sidebar.
  tl.fromTo(
    S,
    { agW: 64, agH: 62, sidebar: 0 },
    { agW: 26, agH: 31, sidebar: 1, duration: dur(F.hand0, F.hand1), ease: 'power2.inOut' },
    P(F.hand0),
  );

  // 5. Beat 1: stack assembly, evaluations 1 to 51, and slow camera orbit.
  tl.fromTo(S, { assemble: 0 }, { assemble: 1, duration: dur(F.asm0, F.asm1), ease: 'power2.out' }, P(F.asm0));
  tl.fromTo(S, { ev: 1 }, { ev: 51, duration: dur(F.ev0, F.ev1), ease: 'none' }, P(F.ev0));
  tl.fromTo(S, { az: -14, el: 33 }, { az: -30, el: 27, duration: dur(F.cam0, F.cam1), ease: 'none' }, P(F.cam0));

  // 6. Beat 2: every word selected in prompt order, each with a crossfade and a hold.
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
  const JUMP = 0.12;

  // Above the phone layout, the window keeps its 1040px desktop layout and scales down as one unit,
  // as a picture of the app does, so a narrow window never reflows its panels or its text.
  const phone = window.matchMedia('(max-width: 760px)');
  function layout() {
    const fit = phone.matches ? 1 : Math.min(1, stack.clientWidth / 1040);
    appWrap.style.setProperty('--at-fit', fit < 0.9995 ? fit.toFixed(4) : '1');
    stickTop = parseFloat(getComputedStyle(stage).top) || 0;
    stackW = stack.clientWidth;
    stackH = stack.clientHeight;
    appW = appWrap.offsetWidth;
    dirty = true;
    logDirty = true;
    if (ftCtrl) ftCtrl.resize();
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

    // Direct scroll-coupled entrance over the receding #notebook panel.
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
      const curBucket = wordBucketAt(clamp01(pinned / P1_END));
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
    if (force || Math.abs(p - M.p) > JUMP) {
      force = false;
      lastP = p;
      gsap.killTweensOf(M);
      M.p = p;
      sync();
    } else if (p !== lastP) {
      lastP = p;
      gsap.to(M, { p, duration: 0.4, ease: 'power3.out', overwrite: true, onUpdate: sync });
    } else if (!isFtCovering && view) {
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
    gsap.killTweensOf(M);
    gsap.killTweensOf(C);
    layout();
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
      M.p = 1;
      lastP1 = -1;
      sync();
    } else {
      lastP1 = -1;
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

  const onViewportChange = () => {
    layout();
    if (reduced) { apply(); } else settle();
  };
  window.addEventListener('scroll', request, { passive: true });
  window.addEventListener('resize', onViewportChange);
  if (mobile.addEventListener) mobile.addEventListener('change', onViewportChange); else mobile.addListener(onViewportChange);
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
    requestView();
  }
  function load() {
    if (loading || !wantData || document.readyState !== 'complete') return;
    loading = true;
    // The U-Net recording on the same page is the first thing a visitor sees, so these larger files wait for it
    // (at most 20 seconds) instead of sharing the connection with it.
    const idleNow = window.requestIdleCallback || ((f) => setTimeout(f, 1));
    const idle = (fn, options) => Promise.race([window.caliperUnetSettled, new Promise((r) => setTimeout(r, 20000))])
      .then(() => idleNow(fn, options));
    idle(async () => {
      const tasks = [loadView()];
      if (ftCtrl) tasks.push(ftCtrl.load(FINETUNE_DATA_URL));
      const results = await Promise.allSettled(tasks);
      const viewOk = results[0].status === 'fulfilled';
      const ftOk = !ftCtrl || (results[1] && results[1].status === 'fulfilled');
      if (!viewOk) fail();
      section.dataset.attribData = viewOk ? 'ready' : 'error';
      section.dataset.finetuneData = ftOk ? 'ready' : 'error';
      layout();
      if (reduced) { M.p = 1; lastP1 = -1; sync(); } else settle();
    }, { timeout: 1500 });
  }
  window.addEventListener('load', load);
  new IntersectionObserver((entries) => {
    if (entries.some((e) => e.isIntersecting)) { wantData = true; load(); }
  }, { rootMargin: '100% 0px' }).observe(section);

  layout();
  sync();
  motion();
}
