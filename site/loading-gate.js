// Shared loading gate for Caliper site demos.
// Matches the Caliper app host loading gate (M15 PR #236): opaque ground panel,
// "View Loading" title, 6 px square bronze progress bar on a rule track, and
// "N of M ready" count, keeping underlying canvases hidden in layout until
// every resource and GPU object is ready to reveal whole.

const STYLE_ID = 'caliper-loading-gate-style';

const STYLE = `
.cal-gate-host { position: relative; }
.cal-gate-host.is-gate-loading > :not(.cal-gate),
.cal-gate-host.is-gate-error > :not(.cal-gate) {
  visibility: hidden !important;
  pointer-events: none !important;
}
.cal-gate {
  position: absolute;
  inset: 0;
  z-index: 20;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 16px;
  box-sizing: border-box;
  background: var(--ground, #181715);
  color: var(--parchment, #e8e0d0);
  font: 13px/1.45 var(--text, "Plex Condensed", -apple-system, "Helvetica Neue", sans-serif);
  -webkit-font-smoothing: antialiased;
}
.cal-gate[hidden] { display: none !important; }
.cal-gate-card {
  width: min(360px, 100%);
  display: flex;
  flex-direction: column;
  text-align: left;
}
.cal-gate-title {
  margin: 0 0 10px;
  font: 16px/1.3 var(--text, "Plex Condensed", -apple-system, "Helvetica Neue", sans-serif);
  color: var(--parchment, #e8e0d0);
}
.cal-gate-track {
  width: 100%;
  height: 6px;
  background: #4b4945;
  overflow: hidden;
  margin: 0 0 12px;
}
.cal-gate-track[hidden] { display: none !important; }
.cal-gate-fill {
  height: 100%;
  width: 0%;
  background: var(--bronze, #b38b59);
}
.cal-gate-detail {
  margin: 0;
  font: 13px/1.45 var(--text, "Plex Condensed", -apple-system, "Helvetica Neue", sans-serif);
  color: var(--secondary, #c1baaa);
  white-space: pre-line;
  font-variant-numeric: tabular-nums;
}
.cal-gate.is-compact { padding: 10px 14px; }
.cal-gate.is-compact .cal-gate-card { width: min(260px, 100%); }
.cal-gate.is-compact .cal-gate-title { margin-bottom: 7px; font-size: 13px; }
.cal-gate.is-compact .cal-gate-track { height: 5px; margin-bottom: 8px; }
.cal-gate.is-compact .cal-gate-detail { font-size: 11.5px; }
`;

function ensureStyle() {
  if (typeof document === 'undefined' || document.getElementById(STYLE_ID)) return;
  const style = document.createElement('style');
  style.id = STYLE_ID;
  style.textContent = STYLE;
  document.head.append(style);
}

/**
 * Mounts an opaque loading gate inside `container`. Underlying children keep
 * their layout dimensions (so canvases size and render before reveal) while
 * staying visually hidden until `reveal()` runs.
 */
export function createLoadingGate(container, { total = 1, compact = false, title = 'View Loading' } = {}) {
  ensureStyle();
  const el = document.createElement('div');
  el.className = compact ? 'cal-gate is-compact' : 'cal-gate';
  el.setAttribute('role', 'status');
  el.setAttribute('aria-live', 'polite');

  const card = document.createElement('div');
  card.className = 'cal-gate-card';

  const titleEl = document.createElement('div');
  titleEl.className = 'cal-gate-title';
  titleEl.textContent = title;

  const trackEl = document.createElement('div');
  trackEl.className = 'cal-gate-track';
  trackEl.setAttribute('role', 'progressbar');
  trackEl.setAttribute('aria-label', title);
  trackEl.setAttribute('aria-valuemin', '0');

  const fillEl = document.createElement('div');
  fillEl.className = 'cal-gate-fill';
  trackEl.append(fillEl);

  const detailEl = document.createElement('p');
  detailEl.className = 'cal-gate-detail';

  card.append(titleEl, trackEl, detailEl);
  el.append(card);

  container.classList.add('cal-gate-host', 'is-gate-loading');
  container.append(el);

  let curTotal = Math.max(1, Number(total) || 1);
  let curReady = 0;

  function setProgress(ready, nextTotal = curTotal, { fraction = null, uploading = false } = {}) {
    curTotal = Math.max(1, Math.floor(Number(nextTotal) || curTotal));
    curReady = Math.max(0, Math.min(curTotal, Math.floor(Number(ready) || 0)));
    const ratio = fraction !== null && Number.isFinite(fraction)
      ? Math.max(0, Math.min(1, fraction))
      : curReady / curTotal;
    container.classList.remove('is-gate-error');
    container.classList.add('is-gate-loading');
    container.dataset.gateState = 'loading';
    container.dataset.gateReady = String(curReady);
    container.dataset.gateTotal = String(curTotal);
    el.hidden = false;
    titleEl.textContent = title;
    trackEl.hidden = false;
    trackEl.setAttribute('aria-valuemax', String(curTotal));
    trackEl.setAttribute('aria-valuenow', String(curReady));
    fillEl.style.width = `${(ratio * 100).toFixed(2)}%`;
    detailEl.textContent = uploading
      ? `${curReady} of ${curTotal} ready\nWait for the GPU upload.`
      : `${curReady} of ${curTotal} ready`;
  }

  function reveal() {
    container.classList.remove('is-gate-loading', 'is-gate-error');
    container.dataset.gateState = 'ready';
    container.dataset.gateReady = String(curTotal);
    container.dataset.gateTotal = String(curTotal);
    el.hidden = true;
  }

  function fail(message, { failTitle = 'View Unavailable' } = {}) {
    container.classList.remove('is-gate-loading');
    container.classList.add('is-gate-error');
    container.dataset.gateState = 'error';
    el.hidden = false;
    titleEl.textContent = failTitle;
    trackEl.hidden = true;
    detailEl.textContent = message;
  }

  function destroy() {
    container.classList.remove('cal-gate-host', 'is-gate-loading', 'is-gate-error');
    delete container.dataset.gateState;
    delete container.dataset.gateReady;
    delete container.dataset.gateTotal;
    el.remove();
  }

  setProgress(0, curTotal);

  return {
    el,
    setProgress,
    reveal,
    fail,
    destroy,
    isReady: () => container.dataset.gateState === 'ready',
  };
}

/**
 * Fetches `url` into a Blob while reporting fractional download progress in [0, 1].
 */
export async function fetchBlobWithProgress(url, name, onFraction) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${name}: HTTP ${response.status}`);
  if (typeof onFraction === 'function' && response.body && typeof response.body.getReader === 'function') {
    const rawLen = Number(response.headers.get('content-length'));
    const total = Number.isFinite(rawLen) && rawLen > 0 ? rawLen : null;
    const reader = response.body.getReader();
    const chunks = [];
    let loaded = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value && value.byteLength) {
        chunks.push(value);
        loaded += value.byteLength;
        if (total) onFraction(Math.min(0.99, loaded / total));
      }
    }
    onFraction(1);
    return new Blob(chunks, { type: response.headers.get('content-type') || '' });
  }
  const blob = await response.blob();
  if (typeof onFraction === 'function') onFraction(1);
  return blob;
}

/**
 * Tracks a set of named resources and emits `{ ready, total, fraction }` on every update.
 */
export function createResourceTracker(initialTotal, onUpdate) {
  let total = Math.max(1, initialTotal);
  const doneKeys = new Set();
  const fractions = new Map();

  function snapshot() {
    let sum = 0;
    for (const v of fractions.values()) sum += v;
    const ready = Math.min(total, doneKeys.size);
    const fraction = Math.max(0, Math.min(1, sum / Math.max(1, total)));
    return { ready, total, fraction };
  }

  function emit() {
    if (typeof onUpdate === 'function') onUpdate(snapshot());
  }

  return {
    setTotal(nextTotal) {
      total = Math.max(1, nextTotal);
      emit();
    },
    setFraction(key, frac) {
      if (doneKeys.has(key)) return;
      const clamped = Math.max(0, Math.min(0.99, Number(frac) || 0));
      fractions.set(key, clamped);
      emit();
    },
    complete(key) {
      doneKeys.add(key);
      fractions.set(key, 1);
      emit();
    },
    snapshot,
  };
}
