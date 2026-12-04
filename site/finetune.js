// Part 3 of Native Workspace (#attribution): Fine-Tune and Fork scroll sequence.
// Maps normalized scroll progress u in [0, 1] into four deterministic beats and
// drives the panel renderer from ./finetune-panels.js. Asset loading stays lazy
// until attribution.js triggers load() when #attribution nears the viewport.
import { loadFinetuneBundle, createFinetunePanels } from './finetune-panels.js?v=202612031600';
import { createLoadingGate } from './loading-gate.js?v=202612031600';

const clamp01 = (v) => Math.min(1, Math.max(0, v));
const ease01 = (v) => {
  const x = clamp01(v);
  return x * x * (3 - 2 * x);
};
const pulse01 = (u, a, b) => (u >= a && u <= b ? Math.sin(clamp01((u - a) / (b - a)) * Math.PI) : 0);

// Beat boundaries within Part 3 normalized progress u in [0, 1].
export const FINETUNE_BEATS = Object.freeze({
  trainEnd: 0.315,
  cursorToPauseStart: 0.295,
  pausePressEnd: 0.335,
  pauseHoldEnd: 0.355,
  forkBtnPressEnd: 0.372,
  forkOpenEnd: 0.385,
  lrApproachEnd: 0.402,
  lrDragEnd: 0.455,
  cursorToApproveStart: 0.460,
  cursorToApproveEnd: 0.495,
  approvePressStart: 0.500,
  approvePressEnd: 0.522,
  reviewEnd: 0.525,
  resumeMoveEnd: 0.542,
  startingEnd: 0.552,
  forkEnd: 0.576,
  resultStart: 0.885,
  resultBlendSpan: 0.035,
});

const REDUCED_STATE = Object.freeze({
  beat: 'result',
  step: 2400,
  run1State: 'exited',
  run2Visible: true,
  run2State: 'exited',
  pausePress: 0,
  forkFormOpen: false,
  forkFormBlend: 0,
  forkBtnPress: 0,
  forkLrLog: -3,
  reviewCardOpen: false,
  reviewCardBlend: 0,
  approvePress: 0,
  run2Blend: 1,
  dualBlend: 1,
  resultBlend: 1,
  cursorPhase: 'none',
  cursorT: 0,
  reduced: true,
});

export function stateAt(rawU, reduced = false) {
  if (reduced) return { ...REDUCED_STATE };

  const u = clamp01(rawU);
  const B = FINETUNE_BEATS;

  // Beat 1 — Training (u in [0.000, 0.315]): finetune-1 advances from step 0 to 800.
  if (u < B.trainEnd) {
    const step = Math.round(800 * clamp01(u / B.trainEnd));
    let cursorPhase = 'none';
    let cursorT = 0;
    if (u >= B.cursorToPauseStart) {
      cursorPhase = 'to-pause';
      cursorT = ease01((u - B.cursorToPauseStart) / (B.trainEnd - B.cursorToPauseStart));
    }
    return {
      beat: 'train',
      step,
      run1State: 'running',
      run2Visible: false,
      run2State: 'starting',
      pausePress: 0,
      forkFormOpen: false,
      forkBtnPress: 0,
      forkLrLog: -4,
      reviewCardOpen: false,
      approvePress: 0,
      dualBlend: 0,
      resultBlend: 0,
      cursorPhase,
      cursorT,
      reduced: false,
    };
  }

  // Beat 2 — Fork at Step 800 (u in [0.315, 0.576)).
  if (u < B.forkEnd) {
    // 0.315 .. 0.355: Pause finetune-1, then glide cursor to Fork button.
    if (u < B.pauseHoldEnd) {
      const pressing = u < B.pausePressEnd;
      return {
        beat: 'fork',
        step: 800,
        run1State: 'paused',
        run2Visible: false,
        run2State: 'starting',
        pausePress: pulse01(u, B.trainEnd, B.pausePressEnd),
        forkFormOpen: false,
        forkBtnPress: 0,
        forkLrLog: -4,
        reviewCardOpen: false,
        approvePress: 0,
        dualBlend: 0,
        resultBlend: 0,
        cursorPhase: pressing ? 'to-pause' : 'to-fork',
        cursorT: pressing ? 1 : ease01((u - B.pausePressEnd) / (B.pauseHoldEnd - B.pausePressEnd)),
        reduced: false,
      };
    }

    // 0.355 .. 0.385: Press Fork button and open Fork finetune-1 form at lr = 1e-4.
    if (u < B.forkOpenEnd) {
      return {
        beat: 'fork',
        step: 800,
        run1State: 'paused',
        run2Visible: false,
        run2State: 'starting',
        pausePress: 0,
        forkFormOpen: true,
        forkBtnPress: pulse01(u, B.pauseHoldEnd, B.forkBtnPressEnd),
        forkLrLog: -4,
        reviewCardOpen: false,
        approvePress: 0,
        dualBlend: 0,
        resultBlend: 0,
        cursorPhase: 'to-fork',
        cursorT: 1,
        reduced: false,
      };
    }

    // 0.385 .. 0.455: Glide cursor to 1e-4 thumb (0.385..0.402), then drag log-scale lr to 1e-3 (-3).
    if (u < B.lrDragEnd) {
      const approaching = u < B.lrApproachEnd;
      const dragFrac = approaching ? 0 : ease01((u - B.lrApproachEnd) / (B.lrDragEnd - B.lrApproachEnd));
      const cursorT = approaching
        ? 0.3 * ease01((u - B.forkOpenEnd) / (B.lrApproachEnd - B.forkOpenEnd))
        : 0.3 + 0.7 * dragFrac;
      return {
        beat: 'fork',
        step: 800,
        run1State: 'paused',
        run2Visible: false,
        run2State: 'starting',
        pausePress: 0,
        forkFormOpen: true,
        forkBtnPress: 0,
        forkLrLog: -4 + dragFrac,
        reviewCardOpen: false,
        approvePress: 0,
        dualBlend: 0,
        resultBlend: 0,
        cursorPhase: 'drag-lr',
        cursorT,
        reduced: false,
      };
    }

    // 0.455 .. 0.525: Review card open (finetune.py, lr = 0.001), glide to Approve and press.
    if (u < B.reviewEnd) {
      let cursorPhase = 'drag-lr';
      let cursorT = 1;
      if (u >= B.cursorToApproveStart) {
        cursorPhase = 'to-approve';
        cursorT = ease01((u - B.cursorToApproveStart) / (B.cursorToApproveEnd - B.cursorToApproveStart));
      }
      const approvePress = pulse01(u, B.approvePressStart, B.approvePressEnd);
      return {
        beat: 'fork',
        step: 800,
        run1State: 'paused',
        run2Visible: false,
        run2State: 'starting',
        pausePress: 0,
        forkFormOpen: true,
        forkBtnPress: 0,
        forkLrLog: -3,
        reviewCardOpen: true,
        approvePress,
        dualBlend: 0,
        resultBlend: 0,
        cursorPhase,
        cursorT,
        reduced: false,
      };
    }

    // 0.525 .. 0.552: finetune-2 appears in Runs panel as starting while cursor clicks Resume on finetune-1.
    // Plots remain at dualBlend = 0 until finetune-2 finishes starting and enters running at 0.552.
    if (u < B.startingEnd) {
      const resumeMove = ease01((u - B.reviewEnd) / (B.resumeMoveEnd - B.reviewEnd));
      const resumePress = pulse01(u, B.resumeMoveEnd, B.startingEnd);
      return {
        beat: 'fork',
        step: 800,
        run1State: 'paused',
        run2Visible: true,
        run2State: 'starting',
        pausePress: resumePress,
        forkFormOpen: false,
        forkBtnPress: 0,
        forkLrLog: -3,
        reviewCardOpen: false,
        approvePress: 0,
        dualBlend: 0,
        resultBlend: 0,
        cursorPhase: 'to-resume',
        cursorT: resumeMove,
        reduced: false,
      };
    }

    // 0.552 .. 0.576: Both runs running at step 800; dual panels blend in smoothly as cursor fades out.
    const dualBlend = ease01((u - B.startingEnd) / (B.forkEnd - B.startingEnd));
    return {
      beat: 'fork',
      step: 800,
      run1State: 'running',
      run2Visible: true,
      run2State: 'running',
      pausePress: 0,
      forkFormOpen: false,
      forkBtnPress: 0,
      forkLrLog: -3,
      reviewCardOpen: false,
      approvePress: 0,
      dualBlend,
      resultBlend: 0,
      cursorPhase: 'hide',
      cursorT: dualBlend,
      reduced: false,
    };
  }

  // Beat 3 — Two Runs (u in [0.575, 0.885]): both runs advance from step 800 to 2400.
  if (u < B.resultStart) {
    const step = 800 + Math.round(1600 * clamp01((u - B.forkEnd) / (B.resultStart - B.forkEnd)));
    return {
      beat: 'dual',
      step,
      run1State: 'running',
      run2Visible: true,
      run2State: 'running',
      pausePress: 0,
      forkFormOpen: false,
      forkBtnPress: 0,
      forkLrLog: -3,
      reviewCardOpen: false,
      approvePress: 0,
      dualBlend: 1,
      resultBlend: 0,
      cursorPhase: 'none',
      cursorT: 0,
      reduced: false,
    };
  }

  // Beat 4 — Result (u in [0.885, 1.000]): both runs exited at step 2400 with final metrics.
  const resultBlend = ease01((u - B.resultStart) / B.resultBlendSpan);
  return {
    beat: 'result',
    step: 2400,
    run1State: 'exited',
    run2Visible: true,
    run2State: 'exited',
    pausePress: 0,
    forkFormOpen: false,
    forkBtnPress: 0,
    forkLrLog: -3,
    reviewCardOpen: false,
    approvePress: 0,
    dualBlend: 1,
    resultBlend,
    cursorPhase: 'none',
    cursorT: 0,
    reduced: false,
  };
}

function stateKeyOf(s) {
  return [
    s.beat,
    s.step,
    s.run1State,
    s.run2Visible ? 1 : 0,
    s.run2State,
    s.pausePress,
    s.forkFormOpen ? 1 : 0,
    (s.forkFormBlend || 0).toFixed(4),
    s.forkBtnPress,
    s.forkLrLog.toFixed(4),
    s.reviewCardOpen ? 1 : 0,
    (s.reviewCardBlend || 0).toFixed(4),
    s.approvePress,
    (s.run2Blend || 0).toFixed(4),
    s.dualBlend.toFixed(4),
    s.resultBlend.toFixed(4),
    s.cursorPhase,
    s.cursorT.toFixed(4),
    s.reduced ? 1 : 0,
  ].join('|');
}

function structKeyOf(s) {
  return [
    s.run1State === 'exited' ? 1 : 0,
    s.run2Visible ? 1 : 0,
    s.forkFormOpen ? 1 : 0,
    s.reviewCardOpen ? 1 : 0,
    s.dualBlend >= 0.05 ? 1 : 0,
    s.dualBlend >= 0.1 ? 1 : 0,
    s.resultBlend > 0.02 ? 1 : 0,
    s.reduced ? 1 : 0,
  ].join('|');
}

export function mountFinetune(containerEl) {
  const panels = createFinetunePanels(containerEl);
  const gate = createLoadingGate(containerEl, { total: 4 });

  const easeOut = (t) => 1 - Math.pow(1 - t, 3);
  function makeGate(durSec) {
    return { active: null, val: 0, from: 0, to: 0, elapsed: 0, dur: durSec, moving: false };
  }
  function setGate(g, next, instant) {
    const b = Boolean(next);
    const target = b ? 1 : 0;
    if (instant) {
      g.active = b;
      g.val = g.from = g.to = target;
      g.elapsed = g.dur;
      g.moving = false;
      return false;
    }
    if (g.active === b && g.to === target) return g.moving;
    g.active = b;
    g.from = g.val;
    g.to = target;
    g.elapsed = 0;
    g.moving = true;
    return true;
  }
  function advanceGate(g, dt) {
    if (!g.moving) return false;
    g.elapsed += dt;
    const t = g.dur > 0 ? Math.min(1, g.elapsed / g.dur) : 1;
    g.val = g.from + (g.to - g.from) * easeOut(t);
    if (t >= 1) { g.val = g.to; g.moving = false; }
    return g.moving;
  }

  const forkFormGate = makeGate(0.36);
  const reviewCardGate = makeGate(0.38);
  const run2Gate = makeGate(0.38);
  const dualGate = makeGate(0.48);
  const resultGate = makeGate(0.42);
  const allGates = [forkFormGate, reviewCardGate, run2Gate, dualGate, resultGate];

  let data = null;
  let loadPromise = null;
  let baseState = stateAt(0, false);
  let currentState = { ...baseState, forkFormBlend: 0, reviewCardBlend: 0, run2Blend: 0 };
  let lastStateKey = '';
  let lastStructKey = '';
  let lastW = 0;
  let lastH = 0;
  let needsResize = true;
  let needsRender = true;
  let isActive = false;
  let gateRaf = 0;
  let gateLast = 0;

  function composeState(src) {
    if (src.reduced) return { ...src };
    const ffB = forkFormGate.val;
    const rvB = reviewCardGate.val;
    const r2B = run2Gate.val;
    const dualB = dualGate.val;
    const resB = resultGate.val;
    return {
      ...src,
      forkFormOpen: ffB > 0.001,
      forkFormBlend: ffB,
      reviewCardOpen: rvB > 0.001,
      reviewCardBlend: rvB,
      run2Visible: r2B > 0.001,
      run2Blend: r2B,
      dualBlend: dualB,
      resultBlend: resB,
    };
  }

  function stepGates(now) {
    gateRaf = 0;
    const dt = gateLast ? Math.min(0.05, Math.max(0, (now - gateLast) / 1000)) : 1 / 60;
    gateLast = now;
    let anyMoving = false;
    for (let i = 0; i < allGates.length; i += 1) {
      if (advanceGate(allGates[i], dt)) anyMoving = true;
    }
    currentState = composeState(baseState);
    if (isActive) flush(currentState);
    if (anyMoving && isActive) {
      gateRaf = requestAnimationFrame(stepGates);
    } else {
      gateLast = 0;
    }
  }

  function flush(state) {
    const w = containerEl.clientWidth;
    const h = containerEl.clientHeight;
    if (w <= 0 || h <= 0) return;

    const sizeChanged = needsResize || w !== lastW || h !== lastH;
    const nextStateKey = stateKeyOf(state);
    const nextStructKey = structKeyOf(state);
    const stateChanged = nextStateKey !== lastStateKey;
    const structChanged = nextStructKey !== lastStructKey;
    if (!needsRender && !sizeChanged && !stateChanged) return;

    lastW = w;
    lastH = h;
    needsResize = false;
    needsRender = false;
    lastStateKey = nextStateKey;
    lastStructKey = nextStructKey;

    if (stateChanged) {
      panels.setState(state);
    }
    if (sizeChanged || structChanged) {
      panels.resize();
      lastW = containerEl.clientWidth;
      lastH = containerEl.clientHeight;
    } else if (!stateChanged) {
      panels.render();
    }
    if (data !== null && !gate.isReady()) {
      gate.reveal();
    }
  }

  function load(baseUrl) {
    if (loadPromise) return loadPromise;
    loadPromise = loadFinetuneBundle(baseUrl, {
      onProgress: ({ ready, total, fraction }) => {
        gate.setProgress(ready, total, { fraction });
      },
    }).then((ftData) => {
      gate.setProgress(4, 4, { fraction: 1, uploading: true });
      data = ftData;
      panels.setData(ftData);
      needsResize = true;
      needsRender = true;
      if (isActive || currentState.reduced) {
        flush(currentState);
      }
      return ftData;
    }, (err) => {
      loadPromise = null;
      gate.fail('The fine-tune data did not load. Reload the page to try again.');
      throw err;
    });
    return loadPromise;
  }

  function setProgress(u, { reduced = false, active = true, instant = false } = {}) {
    isActive = Boolean(active || reduced);
    baseState = stateAt(u, reduced);
    const snap = Boolean(reduced || instant || !isActive);
    const B = FINETUNE_BEATS;
    const cu = clamp01(u);

    let needLoop = false;
    if (setGate(forkFormGate, !reduced && baseState.forkFormOpen, snap)) needLoop = true;
    if (setGate(reviewCardGate, !reduced && baseState.reviewCardOpen, snap)) needLoop = true;
    if (setGate(run2Gate, reduced || baseState.run2Visible, snap)) needLoop = true;
    if (setGate(dualGate, reduced || cu >= B.startingEnd, snap)) needLoop = true;
    if (setGate(resultGate, reduced || cu >= B.resultStart, snap)) needLoop = true;

    currentState = composeState(baseState);
    if (isActive) {
      flush(currentState);
    }
    if (needLoop && isActive && !reduced) {
      if (!gateRaf) {
        gateLast = 0;
        gateRaf = requestAnimationFrame(stepGates);
      }
    } else if (gateRaf && (snap || !isActive)) {
      cancelAnimationFrame(gateRaf);
      gateRaf = 0;
      gateLast = 0;
    }
    return currentState;
  }

  function resize() {
    needsResize = true;
    needsRender = true;
    if (isActive || currentState.reduced) {
      flush(currentState);
    }
  }

  function render() {
    if (isActive || currentState.reduced) {
      needsRender = true;
      flush(currentState);
    }
  }

  return {
    load,
    setProgress,
    resize,
    render,
    getState: () => currentState,
    isLoaded: () => data !== null,
  };
}
