// Native Workspace section (demo 3). One scroll-driven master progress feeds Parts 1 & 2
// (generate.py: Agent Log + 3D Word Attribution) through a paused GSAP timeline, then
// transitions the same window in place into Part 3 (finetune.py: Fine-Tune and Fork).
// Both heavy data bundles (attribution-view.js and assets/finetune/) load lazily when
// #attribution nears the viewport.
import { QUESTION, COMMIT_AT, mountAgentLog } from './attribution-log.js?v=202612022000';
import { mountFinetune, FINETUNE_BEATS } from './finetune.js?v=202612031600';
import { createLoadingGate } from './loading-gate.js?v=202612031600';

const gsap = window.gsap;
const section = document.querySelector('[data-attrib-scroll]');

if (gsap && section) {
  const DATA_URL = new URL('assets/attribution/', document.baseURI);
  const VIEW_URL = './attribution-view.js?v=202612031600';
  const FINETUNE_DATA_URL = new URL('assets/finetune/', document.baseURI);
  const DEFAULT_WORDS = ['a', 'coral', 'reef', 'underwater', 'photograph', 'soft', 'light'];

  const q = (s, r = section) => r.querySelector(s);
  const clamp01 = (v) => Math.min(1, Math.max(0, v));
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
  const FT_SWAP1 = 0.540;

  const commitFrac = typeof COMMIT_AT === 'number' ? clamp01(COMMIT_AT) : 0.92;
  const log0 = 0.058;
  const log1 = 0.430;
  const commitPf = log0 + commitFrac * (log1 - log0);
  const swap0 = Math.min(log1 - 0.022, commitPf + 0.002);
  const swap1 = Math.min(log1, swap0 + 0.022);
  // Beat fractions of Parts 1 & 2 (pf in [0, 1]).
  // Discrete UI beats trigger fast-to-slow ease-out gates at these thresholds; continuous beats scrub smoothly.
  const F = {
    q0: 0.00, q1: 0.052, send: 0.058,
    log0, log1,
    swap0, swap1,
    hand0: swap1 - 0.004,
    asm0: 0.472,
    ev0: 0.488, ev1: 0.682,
    cam0: 0.472, cam1: 0.968,
    // Word selection: every word in prompt order triggers a crisp 320 ms ease-out focus tween.
    w0: 0.692, wStep: 0.044,
  };
  const WORDS = 7;
  const mobile = window.matchMedia('(max-width: 760px)');
  const media = window.matchMedia('(prefers-reduced-motion: reduce)');
  let reduced = media.matches;

  function wordBucketAt(pf) {
    if (pf < F.swap0) return -2;
    if (pf < F.w0) return -1;
    return Math.min(WORDS - 1, Math.floor((pf - F.w0) / F.wStep));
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

  // Continuous values and discrete word-selection tween state.
  const S = {
    qc: 0,
    log: 0,
    ev: 1,
    az: -14,
    el: 33,
  };
  const W = { focus: 0, w0: 0, w1: 0, w2: 0, w3: 0, w4: 0, w5: 0, w6: 0 };
  let lastWordBucket = -2;

  // Click-selection override blended smoothly over scroll selection.
  let userSel = -1;
  let userBucket = -2;
  let userScrollY = 0;
  const C = { blend: 0, w0: 0, w1: 0, w2: 0, w3: 0, w4: 0, w5: 0, w6: 0 };

  // Master smoothed scroll progress across the full 1240vh pin.
  const M = { p: 0 };
  let isFtCovering = false;
  let snapChildren = false;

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

  function paintEntrance() {
    if (reduced) return;
    const v = inGate.value;
    if (v >= 0.9995) {
      app.style.opacity = '';
      app.style.transform = '';
      app.style.pointerEvents = '';
    } else {
      app.style.opacity = v.toFixed(4);
      app.style.transform = `scale(${(0.965 + 0.035 * v).toFixed(4)})`;
      app.style.pointerEvents = v < 0.15 ? 'none' : '';
    }
    if (headPin) {
      const hv = headGate.value;
      headPin.style.opacity = hv > 0.0005 ? (hv < 0.9995 ? hv.toFixed(4) : '1') : '0';
    }
  }

  const inGate = makeGate(0.44, paintEntrance);
  const headGate = makeGate(0.34, paintEntrance);
  const sendGate = makeGate(0.32, requestView);
  const swapGate = makeGate(0.38, requestView);
  const handoverGate = makeGate(0.52, requestView);
  const assembleGate = makeGate(0.55, requestView);
  const ftSwapGate = makeGate(0.46, requestView);

  function drive(ev, effFocus, weights, agWKey, agHKey) {
    if (dirty || agWKey !== lastViewAgW || agHKey !== lastViewAgH) {
      dirty = false;
      lastViewAgW = agWKey;
      lastViewAgH = agHKey;
      view.resize();
    }
    view.set({
      evaluation: ev,
      reveal: reduced ? 1 : swapGate.value,
      assemble: reduced ? 1 : assembleGate.value,
      az: S.az,
      el: S.el,
      focus: effFocus,
      weights,
    });
    view.render();
  }

  function apply() {
    const mp = reduced ? 1 : clamp01(M.p);
    const pf = reduced ? 1 : clamp01(mp / P1_END);
    const sendVal = reduced ? 1 : sendGate.value;
    const swapVal = reduced ? 1 : swapGate.value;
    const handVal = reduced ? 1 : handoverGate.value;

    // Question: types into the input, then sends into the transcript via sendGate.
    const nq = Math.round(S.qc);
    const sent = reduced || sendVal > 0.001;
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

    // Agent/dock proportions (desktop width %, mobile height %) driven by handoverGate.
    const agW = reduced ? 34 : (64 + (26 - 64) * handVal);
    const agH = reduced ? 31 : (62 + (31 - 62) * handVal);
    const agWKey = agW.toFixed(2);
    const agHKey = agH.toFixed(2);
    put('agW', agWKey, (v) => app.style.setProperty('--at-ag-w', v));
    put('agH', agHKey, (v) => app.style.setProperty('--at-ag-h', v));

    // Focused panel header accent and in-place replacement of Image by Word Attribution.
    const panelFocus = (!reduced && swapVal < 0.5) ? 'agent' : 'attr';
    put('focus', panelFocus, (v) => { app.dataset.focus = v; });

    const attrOp = reduced ? 1 : clamp01(swapVal);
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
        sent: sendVal,
        logProgress: reduced ? 1 : S.log,
        sidebarBlend: handVal,
        reduced,
        instant: snapChildren,
      });
      if (needLogLayout) {
        logDirty = false;
        lastLogAgW = agWKey;
        lastLogAgH = agHKey;
        logCtrl.layout();
      }
    }

    // Word Attribution state: blend scroll selection with click selection override.
    const baseFocus = reduced ? 1 : W.focus;
    const baseW = reduced ? [0, 1, 0, 0, 0, 0, 0] : [W.w0, W.w1, W.w2, W.w3, W.w4, W.w5, W.w6];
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

    // In-place handoff into Part 3 (finetune.py) driven by ftSwapGate.
    const ftSwap = reduced ? 1 : ftSwapGate.value;
    const p12Op = reduced ? 1 : (1 - clamp01(ftSwap / 0.42));
    const ftOp = reduced ? 1 : clamp01((ftSwap - 0.42) / 0.58);
    const u = reduced ? 1 : clamp01((mp - FT_SWAP1) / (1 - FT_SWAP1));
    const ftVisible = reduced || ftOp > 0.001;
    const p12Hidden = !reduced && p12Op <= 0.001;
    const ftChrome = !reduced && ftSwap >= 0.42;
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
      ftCtrl.setProgress(ftVisible ? u : 0, { reduced, active: ftVisible, instant: snapChildren });
    }
    snapChildren = false;
  }

  function updateWordSelection(bucket, instant) {
    if (bucket === lastWordBucket && !instant) return;
    lastWordBucket = bucket;
    const focusTarget = bucket >= 0 ? 1 : 0;
    if (instant || reduced) {
      gsap.killTweensOf(W);
      W.focus = focusTarget;
      for (let i = 0; i < WORDS; i += 1) W[`w${i}`] = i === bucket ? 1 : 0;
      return;
    }
    const vars = { focus: focusTarget, duration: 0.32, ease: 'power3.out', overwrite: true, onUpdate: apply };
    for (let i = 0; i < WORDS; i += 1) vars[`w${i}`] = i === bucket ? 1 : 0;
    gsap.to(W, vars);
  }

  function sync(instant = false) {
    const mp = reduced ? 1 : clamp01(M.p);
    const pf = reduced ? 1 : clamp01(mp / P1_END);

    // Continuous scroll-coupled parts: typing, agent log, 51 evaluations, smooth camera orbit.
    S.qc = clamp01((pf - F.q0) / (F.q1 - F.q0)) * promptText.length;
    S.log = clamp01((pf - F.log0) / (F.log1 - F.log0));
    S.ev = 1 + 50 * clamp01((pf - F.ev0) / (F.ev1 - F.ev0));
    const camK = clamp01((pf - F.cam0) / (F.cam1 - F.cam0));
    S.az = -14 + (-30 - (-14)) * camK;
    S.el = 33 + (27 - 33) * camK;

    // Discrete beats triggered at clean scroll thresholds.
    sendGate.set(reduced || pf >= F.q1, instant || reduced);
    swapGate.set(reduced || pf >= F.swap0, instant || reduced);
    handoverGate.set(reduced || pf >= F.hand0, instant || reduced);
    assembleGate.set(reduced || pf >= F.asm0, instant || reduced);
    ftSwapGate.set(reduced || mp >= FT_SWAP0, instant || reduced);
    updateWordSelection(reduced ? 1 : wordBucketAt(pf), instant || reduced);

    if (instant) snapChildren = true;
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

  // ---- Scroll driver ----
  let visible = false;
  let force = true;
  let raf = 0;
  let stickTop = 0;
  let lastP = -1;
  const JUMP = 0.18;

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

    const p = pinned;
    const jumped = force || Math.abs(p - M.p) > JUMP;
    inGate.set(approach >= 0.16 || pinned > 0, jumped);
    headGate.set(approach >= 0.34 || pinned > 0, jumped);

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

    if (jumped) {
      force = false;
      lastP = p;
      gsap.killTweensOf(M);
      M.p = p;
      sync(true);
    } else if (p !== lastP) {
      lastP = p;
      gsap.to(M, { p, duration: 0.24, ease: 'power2.out', overwrite: true, onUpdate: () => sync(false) });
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
    gsap.killTweensOf(W);
    layout();
    if (reduced) {
      inGate.set(true, true);
      headGate.set(true, true);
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
      sync(true);
    } else {
      lastWordBucket = -2;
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

  // ---- Lazy data behind the loading gate: reveal whole once every asset and GPU object is ready ----
  const imgVp = q('.at-vp');
  // The tile is the largest square inside the viewport's padding box, measured here so it never depends on container-query units.
  const tileEl = q('.at-tile');
  function fitTile() {
    if (!imgVp || !tileEl) return;
    const cs = getComputedStyle(imgVp);
    const w = imgVp.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
    const h = imgVp.clientHeight - parseFloat(cs.paddingTop) - parseFloat(cs.paddingBottom);
    const side = Math.max(0, Math.floor(Math.min(w, h)));
    if (side > 0) tileEl.style.setProperty('--at-tile', side + 'px');
  }
  if (imgVp && typeof ResizeObserver !== 'undefined') new ResizeObserver(fitTile).observe(imgVp);
  window.addEventListener('resize', fitTile);
  fitTile();
  const stageGate = stage3d ? createLoadingGate(stage3d, { total: 3 }) : null;
  const imgGate = imgVp ? createLoadingGate(imgVp, { total: 3, compact: true }) : null;
  let wantData = false;
  let loading = false;
  let onScreenNow = false;
  let wakeWait = null;
  const onScreenPromise = new Promise((r) => { wakeWait = r; });

  async function loadView() {
    const mod = await import(VIEW_URL);
    const d = await mod.loadAttribution(DATA_URL, {
      onProgress: ({ ready, total, fraction }) => {
        stageGate?.setProgress(ready, total, { fraction });
        imgGate?.setProgress(ready, total, { fraction });
      },
    });
    stageGate?.setProgress(3, 3, { fraction: 1, uploading: true });
    imgGate?.setProgress(3, 3, { fraction: 1, uploading: true });
    section.style.setProperty('--at-atlas', `url("${d.framesUrl}")`);
    data = d;
    try {
      view = mod.createAttributionView(stage3d, d, {
        interactive: true,
        onRequest: requestView,
        onSelect: handleSelect,
      });
    } catch (err) {
      section.classList.add('is-static');
      imgGate?.reveal();
      stageGate?.fail('WebGL is not available in this browser.');
      throw err;
    }
    layout();
    sync(true);
    view.render();
    requestAnimationFrame(() => {
      stageGate?.reveal();
      imgGate?.reveal();
      requestView();
    });
  }
  function load() {
    if (loading || !wantData) return;
    loading = true;
    section.dataset.attribData = 'loading';
    section.dataset.finetuneData = 'loading';
    // Offscreen, let the U-Net recording finish first so it gets the bandwidth; as soon as the
    // visitor actually reaches #attribution on screen, start loading immediately.
    const idleNow = window.requestIdleCallback || ((f) => setTimeout(f, 1));
    const readyToStart = onScreenNow
      ? Promise.resolve()
      : Promise.race([
          window.caliperUnetSettled || Promise.resolve(),
          onScreenPromise,
          new Promise((r) => setTimeout(r, 20000)),
        ]);
    readyToStart.then(() => {
      const startBoth = async () => {
        const tasks = [loadView()];
        if (ftCtrl) tasks.push(ftCtrl.load(FINETUNE_DATA_URL));
        const results = await Promise.allSettled(tasks);
        const viewOk = results[0].status === 'fulfilled';
        const ftOk = !ftCtrl || (results[1] && results[1].status === 'fulfilled');
        if (!viewOk && stageGate && !stageGate.isReady() && stage3d.dataset.gateState !== 'error') {
          stageGate.fail('The attribution data did not load. Reload the page to try again.');
          imgGate?.fail('The attribution data did not load. Reload the page to try again.');
        }
        section.dataset.attribData = viewOk ? 'ready' : 'error';
        section.dataset.finetuneData = ftOk ? 'ready' : 'error';
        layout();
        if (reduced) { M.p = 1; sync(true); } else requestView();
      };
      if (onScreenNow) void startBoth();
      else idleNow(() => { void startBoth(); }, { timeout: 1500 });
    });
  }
  new IntersectionObserver((entries) => {
    if (entries.some((e) => e.isIntersecting)) {
      onScreenNow = true;
      wantData = true;
      if (wakeWait) { wakeWait(); wakeWait = null; }
      load();
    }
  }, { rootMargin: '0px' }).observe(section);
  new IntersectionObserver((entries) => {
    if (entries.some((e) => e.isIntersecting)) { wantData = true; load(); }
  }, { rootMargin: '100% 0px' }).observe(section);

  layout();
  sync(true);
  motion();
}
