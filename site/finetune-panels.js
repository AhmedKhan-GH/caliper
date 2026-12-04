// Fine-Tune and Fork panels, data loader, and 2D canvas views for the Native Workspace section.
// Renders Caliper App's managed-run workspace directly from recorded Stable Diffusion 1.5 LoRA
// fine-tune data (bundle.json, samples-parent.jpg, samples-fork.jpg, photos.jpg).
import { fetchBlobWithProgress, createResourceTracker } from './loading-gate.js?v=202612031600';

const RUN_PARENT_ID = 'finetune-1';
const RUN_FORK_ID = 'finetune-2';
const SCRIPT_NAME = 'finetune.py';
const NOAA_CREDIT = 'Training photos: NOAA, public domain';
const SMOOTH_ALPHA = 0.03;
const MIN_NORM_VMAX = 5.0;
const LR_LOG_MIN = -7;
const LR_LOG_MAX = -3;

// Sternbild theme and data colors (from Caliper scripts/shared_colors.json).
const COL_DEEP = '#12110f';
const COL_RULE_FAINT = '#2c2b28';
const COL_RULE = '#393836';
const COL_PARCHMENT = '#e8e0d0';
const COL_SECONDARY = '#c1baaa';
const COL_FAINT = '#8f897c';
const COL_BRONZE = '#b38b59';
const COL_SMALT_RAW = 'rgba(70, 119, 173, 0.25)';
const COL_SMALT_LINE = '#588cc4';
const COL_SMALT_SWATCH = '#4677ad';
const COL_VERDIGRIS_RAW = 'rgba(60, 169, 156, 0.24)';
const COL_VERDIGRIS_LINE = '#3ca99c';

// Caliper viridis poly6 coefficients (from scripts/shared_colors.json).
const VIRIDIS_POLY6 = [
  [0.2777273272234177, 0.005407344544966578, 0.3340998053353061],
  [0.1050930431085774, 1.404613529898575, 1.384590162594685],
  [-0.3308618287255563, 0.214847559468213, 0.09509516302823659],
  [-4.634230498983486, -5.799100973351585, -19.33244095627987],
  [6.228269936347081, 14.17993336680509, 56.69055260068105],
  [4.776384997670288, -13.74514537774601, -65.35303263337234],
  [-5.435455855934631, 4.645852612178535, 26.3124352495832],
];

const VIRIDIS_LUT = new Uint8Array(256 * 4);
{
  for (let i = 0; i < 256; i += 1) {
    const t = i / 255;
    let r = 0;
    let g = 0;
    let b = 0;
    for (let k = VIRIDIS_POLY6.length - 1; k >= 0; k -= 1) {
      const c = VIRIDIS_POLY6[k];
      r = r * t + c[0];
      g = g * t + c[1];
      b = b * t + c[2];
    }
    const o = i * 4;
    VIRIDIS_LUT[o] = Math.round(Math.min(1, Math.max(0, r)) * 255);
    VIRIDIS_LUT[o + 1] = Math.round(Math.min(1, Math.max(0, g)) * 255);
    VIRIDIS_LUT[o + 2] = Math.round(Math.min(1, Math.max(0, b)) * 255);
    VIRIDIS_LUT[o + 3] = 255;
  }
}

const DEFAULT_STATE = {
  beat: 'train',
  step: 0,
  run1State: 'running',
  run2Visible: false,
  run2Blend: 0,
  run2State: 'starting',
  pausePress: 0,
  forkFormOpen: false,
  forkFormBlend: 0,
  forkBtnPress: 0,
  forkLrLog: -4,
  reviewCardOpen: false,
  reviewCardBlend: 0,
  approvePress: 0,
  dualBlend: 0,
  resultBlend: 0,
  cursorPhase: 'none',
  cursorT: 0,
  reduced: false,
};

const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const clamp01 = (v) => clamp(v, 0, 1);
const ease01 = (v) => {
  const x = clamp01(v);
  return x * x * (3 - 2 * x);
};
const lerp = (a, b, k) => a + (b - a) * k;

function formatSciLr(log10Val) {
  const v = Math.pow(10, clamp(log10Val, LR_LOG_MIN, LR_LOG_MAX));
  if (Math.abs(log10Val - Math.round(log10Val)) < 0.015) {
    return `1e${Math.round(log10Val)}`;
  }
  const exp = Math.floor(Math.log10(v));
  const mant = v / Math.pow(10, exp);
  const rounded = Math.round(mant * 10) / 10;
  if (rounded >= 10) return `1e${exp + 1}`;
  return `${rounded.toFixed(1)}e${exp}`;
}

function formatDecimalLr(log10Val) {
  const v = Math.pow(10, clamp(log10Val, LR_LOG_MIN, LR_LOG_MAX));
  if (Math.abs(log10Val - (-3)) < 0.015) return '0.001';
  if (Math.abs(log10Val - (-4)) < 0.015) return '0.0001';
  return Number(v.toPrecision(2)).toString();
}

function formatRate(val) {
  if (!Number.isFinite(val) || val <= 0) return '1e-4';
  return formatSciLr(Math.log10(val));
}

function meanSliceLast(arr, count) {
  if (!Array.isArray(arr) || !arr.length) return 0;
  const n = Math.min(arr.length, count);
  let sum = 0;
  for (let i = arr.length - n; i < arr.length; i += 1) sum += arr[i];
  return sum / n;
}

function normalizeBaseUrl(baseUrl) {
  const raw = baseUrl instanceof URL ? baseUrl.href : String(baseUrl || 'assets/finetune/');
  const withSlash = raw.endsWith('/') ? raw : `${raw}/`;
  return new URL(withSlash, typeof document === 'undefined' ? 'http://localhost/' : document.baseURI);
}

async function fetchOk(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  return res;
}

async function decodeImageBlob(blob, label) {
  if (typeof createImageBitmap === 'function') {
    try {
      return await createImageBitmap(blob, {
        colorSpaceConversion: 'none',
        premultiplyAlpha: 'none',
        imageOrientation: 'none',
      });
    } catch {
      // Fall back to HTMLImageElement if createImageBitmap options are unsupported.
    }
  }
  const objUrl = URL.createObjectURL(blob);
  try {
    const img = new Image();
    img.decoding = 'async';
    img.src = objUrl;
    if (typeof img.decode === 'function') {
      await img.decode();
    } else {
      await new Promise((resolve, reject) => {
        img.onload = () => resolve();
        img.onerror = () => reject(new Error(`${label}: decode failed`));
      });
    }
    return img;
  } finally {
    URL.revokeObjectURL(objUrl);
  }
}

function computeNormStats(normsMatrix) {
  const n = normsMatrix.length;
  const totals = new Float32Array(n);
  const cumMaxCell = new Float32Array(n);
  let runningMax = 0;
  for (let i = 0; i < n; i += 1) {
    const row = normsMatrix[i];
    let sumSq = 0;
    for (let j = 0; j < row.length; j += 1) {
      const v = row[j];
      sumSq += v * v;
      if (v > runningMax) runningMax = v;
    }
    totals[i] = Math.sqrt(sumSq);
    cumMaxCell[i] = runningMax;
  }
  return { totals, cumMaxCell };
}

function computeSmoothLoss(parentLoss, forkLoss, forkAt) {
  const pLen = parentLoss.length;
  const parentSmooth = new Float32Array(pLen);
  let v = pLen > 0 ? parentLoss[0] : 0;
  for (let i = 0; i < pLen; i += 1) {
    v = i === 0 ? parentLoss[0] : SMOOTH_ALPHA * parentLoss[i] + (1 - SMOOTH_ALPHA) * v;
    parentSmooth[i] = v;
  }

  const fLen = forkLoss.length;
  const forkSmooth = new Float32Array(fLen);
  const seedIdx = clamp(forkAt - 2, 0, Math.max(0, pLen - 1));
  let vf = pLen > 0 ? parentSmooth[seedIdx] : (fLen > 0 ? forkLoss[0] : 0);
  for (let i = 0; i < fLen; i += 1) {
    vf = SMOOTH_ALPHA * forkLoss[i] + (1 - SMOOTH_ALPHA) * vf;
    forkSmooth[i] = vf;
  }

  return { parentSmooth, forkSmooth };
}

const bundleCache = new Map();

export function loadFinetuneBundle(baseUrl, { onProgress = null } = {}) {
  const base = normalizeBaseUrl(baseUrl);
  const key = base.href;
  let entry = bundleCache.get(key);

  if (!entry) {
    const listeners = new Set();
    let latest = { ready: 0, total: 4, fraction: 0 };
    const notify = (p) => {
      latest = p;
      for (const fn of listeners) fn(p);
    };

    const task = (async () => {
      const tracker = createResourceTracker(4, notify);
      const bundleBlob = await fetchBlobWithProgress(
        new URL('bundle.json', base),
        'bundle.json',
        (f) => tracker.setFraction('bundle', f * 0.9),
      );
      const bundle = JSON.parse(await bundleBlob.text());
      const parent = bundle && bundle.runs && bundle.runs.parent;
      const fork = bundle && bundle.runs && bundle.runs.fork;
      const photos = bundle && bundle.photos;
      if (!parent || !fork || !photos || !Array.isArray(bundle.groups)) {
        throw new Error('finetune bundle.json: unexpected schema');
      }
      tracker.complete('bundle');

      const pFile = (parent.samples && parent.samples.file) || 'samples-parent.jpg';
      const fFile = (fork.samples && fork.samples.file) || 'samples-fork.jpg';
      const phFile = photos.file || 'photos.jpg';

      const loadImg = async (file, id) => {
        const blob = await fetchBlobWithProgress(
          new URL(file, base),
          file,
          (f) => tracker.setFraction(id, f * 0.85),
        );
        const img = await decodeImageBlob(blob, file);
        tracker.complete(id);
        return img;
      };

      const [samplesParent, samplesFork, photosImg] = await Promise.all([
        loadImg(pFile, 'parent'),
        loadImg(fFile, 'fork'),
        loadImg(phFile, 'photos'),
      ]);

      const forkAt = (bundle.fork && bundle.fork.at) || fork.start || 800;
      const parentLr = (bundle.fork && bundle.fork.parent_lr) || parent.lr[0];
      const forkLr = (bundle.fork && bundle.fork.lr) || fork.lr[0];

      const { parentSmooth, forkSmooth } = computeSmoothLoss(parent.loss, fork.loss, forkAt);
      const parentNormStats = computeNormStats(parent.norms);
      const forkNormStats = computeNormStats(fork.norms);

      const parentMeanLossLast100 = meanSliceLast(parent.loss, 100);
      const forkMeanLossLast100 = meanSliceLast(fork.loss, 100);
      const parentFinalNorm = parentNormStats.totals[parentNormStats.totals.length - 1] || 0;
      const forkFinalNorm = forkNormStats.totals[forkNormStats.totals.length - 1] || 0;

      return {
        bundle,
        parent,
        fork,
        groups: bundle.groups,
        photos,
        forkAt,
        parentLr,
        forkLr,
        lrMin: parentLr / 1000,
        lrMax: parentLr * 10,
        parentSmoothLoss: parentSmooth,
        forkSmoothLoss: forkSmooth,
        parentTotalNorms: parentNormStats.totals,
        forkTotalNorms: forkNormStats.totals,
        parentCumMaxCell: parentNormStats.cumMaxCell,
        forkCumMaxCell: forkNormStats.cumMaxCell,
        parentMeanLossLast100,
        forkMeanLossLast100,
        parentFinalNorm,
        forkFinalNorm,
        parentStepSec: parent.step_sec_median,
        forkStepSec: fork.step_sec_median,
        images: {
          samplesParent,
          samplesFork,
          photos: photosImg,
        },
        samplesParent,
        samplesFork,
        photosImg,
      };
    })();

    entry = { task, listeners, getLatest: () => latest };
    bundleCache.set(key, entry);
    task.catch(() => {
      if (bundleCache.get(key) === entry) bundleCache.delete(key);
    });
  }

  if (typeof onProgress === 'function') {
    entry.listeners.add(onProgress);
    onProgress(entry.getLatest());
    const detach = () => { entry.listeners.delete(onProgress); };
    entry.task.then(detach, detach);
  }
  return entry.task;
}

// ---- Canvas Helpers ----

function makeOffscreen(w, h) {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  return { canvas: c, ctx: c.getContext('2d') };
}

function createColorbarCanvas() {
  const { canvas, ctx } = makeOffscreen(1, 256);
  if (ctx) {
    const img = ctx.createImageData(1, 256);
    for (let y = 0; y < 256; y += 1) {
      const lutIdx = (255 - y) * 4;
      const dst = y * 4;
      img.data[dst] = VIRIDIS_LUT[lutIdx];
      img.data[dst + 1] = VIRIDIS_LUT[lutIdx + 1];
      img.data[dst + 2] = VIRIDIS_LUT[lutIdx + 2];
      img.data[dst + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }
  return canvas;
}

function sizeCanvasToBox(canvas) {
  // Layout size, so text and lines scale with the window; the backing store follows the on-screen size.
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  if (!(w > 0 && h > 0)) return null;
  const shown = canvas.getBoundingClientRect().width / w;
  const dpr = Math.min(window.devicePixelRatio || 1, 2) * Math.max(0.25, Math.round(shown * 20) / 20);
  const pw = Math.max(1, Math.round(w * dpr));
  const ph = Math.max(1, Math.round(h * dpr));
  if (canvas.width !== pw || canvas.height !== ph) {
    canvas.width = pw;
    canvas.height = ph;
  }
  return { w, h, dpr };
}

function fillNormImageData(imgData, normsMatrix, count, vmax) {
  const out = imgData.data;
  const cols = imgData.width;
  const rows = imgData.height;
  const inv = vmax > 0 ? 255 / vmax : 0;
  for (let c = 0; c < count; c += 1) {
    const rowVals = normsMatrix[c];
    for (let r = 0; r < rows; r += 1) {
      const v = rowVals[r];
      const lut = clamp(Math.round(v * inv), 0, 255) * 4;
      const o = (r * cols + c) * 4;
      out[o] = VIRIDIS_LUT[lut];
      out[o + 1] = VIRIDIS_LUT[lut + 1];
      out[o + 2] = VIRIDIS_LUT[lut + 2];
      out[o + 3] = 255;
    }
  }
}

// ---- Panel Surface Construction ----

function buildMarkup() {
  return `
<div class="ft-surface" data-ft-surface>
  <div class="ft-ctlbar" data-ft-ctlbar>
    <span class="ft-ctl-label">Run</span>
    <span class="ft-badge" data-ft-ctlstate data-state="running">running · step 0</span>
    <div class="ft-ctl-btns">
      <button type="button" class="ft-btn" data-ft-pause aria-pressed="false">Pause</button>
      <button type="button" class="ft-btn" data-ft-step>Step</button>
    </div>
    <span class="ft-ctl-sep" aria-hidden="true"></span>
    <span class="ft-ctl-param"><span class="ft-ctl-k">lr</span> <span class="ft-ctl-v" data-ft-ctllr>--</span><span class="ft-ctl-range" data-ft-ctlrange>--</span></span>
    <span class="ft-ctl-pace" data-ft-pace>-- s/step</span>
  </div>

  <div class="ft-grid">
    <div class="ft-col-left">
      <section class="ft-panel ft-p-runs" aria-label="Runs">
        <div class="at-head"><span class="at-label">Runs</span><span class="ft-hmeta">${SCRIPT_NAME}</span></div>
        <div class="ft-runs-body">
          <div class="ft-run-list">
            <div class="ft-run-row" data-ft-run="1">
              <div class="ft-run-top">
                <span class="ft-swatch is-p" aria-hidden="true"></span>
                <span class="ft-run-id">${RUN_PARENT_ID}</span>
                <span class="ft-run-state" data-ft-run1-state data-state="running">running · step 0</span>
                <span class="ft-run-acts">
                  <button type="button" class="ft-btn ft-btn-sm" data-ft-fork>Fork</button>
                  <button type="button" class="ft-btn ft-btn-sm" data-ft-stop1>Stop</button>
                  <span class="ft-exit" data-ft-exit1 hidden>exit 0</span>
                </span>
              </div>
              <div class="ft-run-sub" data-ft-run1-sub>lr --</div>
            </div>

            <div class="ft-run-row" data-ft-run="2" hidden>
              <div class="ft-run-top">
                <span class="ft-swatch is-f" aria-hidden="true"></span>
                <span class="ft-run-id">${RUN_FORK_ID}</span>
                <span class="ft-run-state" data-ft-run2-state data-state="starting">starting</span>
                <span class="ft-run-acts">
                  <button type="button" class="ft-btn ft-btn-sm" data-ft-fork2 hidden>Fork</button>
                  <button type="button" class="ft-btn ft-btn-sm" data-ft-stop2>Stop</button>
                  <span class="ft-exit" data-ft-exit2 hidden>exit 0</span>
                </span>
              </div>
              <div class="ft-run-sub" data-ft-run2-sub>parent ${RUN_PARENT_ID} · lr --</div>
            </div>
          </div>

          <div class="ft-fork-form" data-ft-forkform hidden>
            <div class="ft-ff-head">
              <span class="ft-ff-title">Fork ${RUN_PARENT_ID}</span>
              <span class="ft-ff-id">id ${RUN_FORK_ID}</span>
            </div>
            <div class="ft-slider-row">
              <span class="ft-sl-name">lr</span>
              <div class="ft-slider-track" data-ft-lrtrack>
                <div class="ft-slider-rail"></div>
                <div class="ft-slider-fill" data-ft-lrfill></div>
                <span class="ft-sl-tick" style="left:0%"></span>
                <span class="ft-sl-tick" style="left:25%"></span>
                <span class="ft-sl-tick" style="left:50%"></span>
                <span class="ft-sl-tick" style="left:75%"></span>
                <span class="ft-sl-tick" style="left:100%"></span>
                <div class="ft-slider-thumb" data-ft-lrthumb></div>
              </div>
              <span class="ft-sl-val" data-ft-lrval>1e-4</span>
            </div>
            <div class="ft-slider-ticks" aria-hidden="true">
              <span>1e-7</span><span>1e-6</span><span>1e-5</span><span>1e-4</span><span>1e-3</span>
            </div>
          </div>

          <div class="ft-review" data-ft-reviewcard hidden>
            <div class="ft-rv-head">
              <span class="ft-rv-tag">REVIEW</span>
              <span class="ft-rv-cmd">run.fork</span>
            </div>
            <div class="ft-rv-text" data-ft-rvtext></div>
            <div class="ft-rv-acts">
              <button type="button" class="ft-btn ft-btn-approve" data-ft-approve>Approve</button>
              <button type="button" class="ft-btn" data-ft-cancel>Cancel</button>
            </div>
          </div>
        </div>
      </section>

      <section class="ft-panel ft-p-photo" aria-label="Training Photo">
        <div class="at-head"><span class="at-label">Training Photo</span><span class="ft-hmeta" data-ft-tmeta>t = --</span></div>
        <div class="ft-photo-body">
          <div class="ft-photo-frame">
            <canvas class="ft-photo-canvas" data-ft-photo width="160" height="160"></canvas>
          </div>
          <div class="ft-photo-meta">
            <div class="ft-photo-stat" data-ft-pstat>Photo -- · Timestep t = --</div>
            <div class="ft-photo-cap" data-ft-pcap></div>
            <div class="ft-photo-credit">${NOAA_CREDIT}</div>
          </div>
        </div>
      </section>
    </div>

    <div class="ft-col-right">
      <section class="ft-panel ft-p-sample" aria-label="Sample">
        <div class="at-head"><span class="at-label">Sample</span><span class="ft-hmeta" data-ft-sample-meta>--</span></div>
        <div class="ft-sample-body" data-ft-samplebody data-dual="0">
          <div class="ft-sample-grid" data-ft-samplegrid>
            <div class="ft-scard" data-ft-scard="1">
              <div class="ft-scard-head">
                <span class="ft-swatch is-p" aria-hidden="true"></span>
                <span class="ft-scard-name" data-ft-stitle1>${RUN_PARENT_ID}</span>
                <span class="ft-scard-step" data-ft-sstep1>sample step 0</span>
              </div>
              <div class="ft-sample-frame">
                <canvas class="ft-sample-canvas" data-ft-scanvas1 width="384" height="384"></canvas>
              </div>
              <div class="ft-res" data-ft-result="1" hidden>
                <span class="ft-res-item" data-ft-res-loss-wrap1>mean loss: <b data-ft-res-loss1>--</b></span>
                <span class="ft-res-item">update norm: <b data-ft-res-norm1>--</b></span>
              </div>
            </div>

            <div class="ft-scard" data-ft-scard="2" hidden>
              <div class="ft-scard-head">
                <span class="ft-swatch is-f" aria-hidden="true"></span>
                <span class="ft-scard-name" data-ft-stitle2>${RUN_FORK_ID}</span>
                <span class="ft-scard-step" data-ft-sstep2>step --</span>
              </div>
              <div class="ft-sample-frame">
                <canvas class="ft-sample-canvas" data-ft-scanvas2 width="384" height="384"></canvas>
              </div>
              <div class="ft-res is-fork" data-ft-result="2" hidden>
                <span class="ft-res-item" data-ft-res-loss-wrap2>mean loss: <b data-ft-res-loss2>--</b></span>
                <span class="ft-res-item">update norm: <b data-ft-res-norm2>--</b></span>
              </div>
            </div>
          </div>
        </div>
      </section>

      <div class="ft-subrow">
        <section class="ft-panel ft-p-loss" aria-label="Loss">
          <div class="at-head"><span class="at-label">Loss</span><span class="ft-hmeta" data-ft-loss-meta>live:loss · live:lr</span></div>
          <div class="ft-legend-bar" data-ft-loss-legend hidden>
            <span class="ft-leg-item"><i class="ft-swatch is-p" aria-hidden="true"></i><span>run:${RUN_PARENT_ID}/loss</span></span>
            <span class="ft-leg-item"><i class="ft-swatch is-f" aria-hidden="true"></i><span>run:${RUN_FORK_ID}/loss</span></span>
          </div>
          <div class="ft-plot-wrap">
            <canvas class="ft-plot-canvas" data-ft-loss-canvas></canvas>
          </div>
        </section>

        <section class="ft-panel ft-p-weights" aria-label="Weights">
          <div class="at-head"><span class="at-label">Weights</span><span class="ft-hmeta" data-ft-norm-meta>LoRA attn</span></div>
          <div class="ft-plot-wrap">
            <canvas class="ft-plot-canvas" data-ft-norm-canvas></canvas>
          </div>
        </section>
      </div>
    </div>
  </div>

  <svg class="ft-cursor" data-ft-cursor viewBox="0 0 18 22" width="16" height="20" aria-hidden="true">
    <path d="M2 1.5l12.5 10.2-5.4.7 3.1 6.4-2.4 1.2-3.1-6.4-4.7 3.8z" fill="#e8e0d0" stroke="#12110f" stroke-width="1.4" stroke-linejoin="round"/>
  </svg>
</div>`;
}

export function createFinetunePanels(containerEl, options = {}) {
  if (!containerEl) throw new Error('createFinetunePanels: containerEl is required');
  containerEl.innerHTML = buildMarkup();

  const q = (sel) => containerEl.querySelector(sel);
  const surface = q('[data-ft-surface]');
  const ctlStateEl = q('[data-ft-ctlstate]');
  const pauseBtn = q('[data-ft-pause]');
  const stepBtn = q('[data-ft-step]');
  const ctlLrEl = q('[data-ft-ctllr]');
  const ctlRangeEl = q('[data-ft-ctlrange]');
  const paceEl = q('[data-ft-pace]');

  const run1StateEl = q('[data-ft-run1-state]');
  const run1SubEl = q('[data-ft-run1-sub]');
  const forkBtn = q('[data-ft-fork]');
  const stop1Btn = q('[data-ft-stop1]');
  const exit1El = q('[data-ft-exit1]');

  const run2Row = q('[data-ft-run="2"]');
  const run2StateEl = q('[data-ft-run2-state]');
  const run2SubEl = q('[data-ft-run2-sub]');
  const fork2Btn = q('[data-ft-fork2]');
  const stop2Btn = q('[data-ft-stop2]');
  const exit2El = q('[data-ft-exit2]');

  const forkFormEl = q('[data-ft-forkform]');
  const lrTrackEl = q('[data-ft-lrtrack]');
  const lrFillEl = q('[data-ft-lrfill]');
  const lrThumbEl = q('[data-ft-lrthumb]');
  const lrValEl = q('[data-ft-lrval]');

  const reviewCardEl = q('[data-ft-reviewcard]');
  const reviewTextEl = q('[data-ft-rvtext]');
  const approveBtn = q('[data-ft-approve]');

  const sampleMetaEl = q('[data-ft-sample-meta]');
  const sampleBodyEl = q('[data-ft-samplebody]');
  const sCard2 = q('[data-ft-scard="2"]');
  const sTitle1El = q('[data-ft-stitle1]');
  const sTitle2El = q('[data-ft-stitle2]');
  const sStep1El = q('[data-ft-sstep1]');
  const sStep2El = q('[data-ft-sstep2]');
  const sCanvas1 = q('[data-ft-scanvas1]');
  const sCanvas2 = q('[data-ft-scanvas2]');
  const sCtx1 = sCanvas1 ? sCanvas1.getContext('2d') : null;
  const sCtx2 = sCanvas2 ? sCanvas2.getContext('2d') : null;
  const res1El = q('[data-ft-result="1"]');
  const res2El = q('[data-ft-result="2"]');
  const resLossWrap1El = q('[data-ft-res-loss-wrap1]');
  const resLossWrap2El = q('[data-ft-res-loss-wrap2]');
  const resNorm1El = q('[data-ft-res-norm1]');
  const resNorm2El = q('[data-ft-res-norm2]');

  const lossMetaEl = q('[data-ft-loss-meta]');
  const lossLegendEl = q('[data-ft-loss-legend]');
  const lossCanvas = q('[data-ft-loss-canvas]');
  const lossCtx = lossCanvas ? lossCanvas.getContext('2d') : null;

  const normMetaEl = q('[data-ft-norm-meta]');
  const normCanvas = q('[data-ft-norm-canvas]');
  const normCtx = normCanvas ? normCanvas.getContext('2d') : null;

  const photoTMetaEl = q('[data-ft-tmeta]');
  const photoCanvas = q('[data-ft-photo]');
  const photoCtx = photoCanvas ? photoCanvas.getContext('2d') : null;
  const photoStatEl = q('[data-ft-pstat]');
  const photoCapEl = q('[data-ft-pcap]');

  const cursorEl = q('[data-ft-cursor]');

  const colorbarCanvas = createColorbarCanvas();
  let offParent = null;
  let offParentImg = null;
  let offFork = null;
  let offForkImg = null;

  let data = null;
  let state = { ...DEFAULT_STATE };
  let lastCursorPos = null;

  // Memoization keys to skip redundant DOM writes and canvas blits.
  const domMemo = Object.create(null);
  let lastSample1Key = '';
  let lastSample2Key = '';
  let lastPhotoKey = '';
  let lastLossKey = '';
  let lastNormKey = '';
  let lastCursorKey = '';

  function memo(key, val, apply) {
    if (domMemo[key] === val) return;
    domMemo[key] = val;
    apply(val);
  }

  function invalidateCanvases() {
    lastSample1Key = '';
    lastSample2Key = '';
    lastPhotoKey = '';
    lastLossKey = '';
    lastNormKey = '';
    lastCursorKey = '';
  }

  function applyBundleStaticMeta() {
    if (!data) return;
    const { bundle, parentLr, forkLr, lrMin, lrMax } = data;
    const pRate = formatRate(parentLr);
    const fRate = formatRate(forkLr);

    if (ctlRangeEl) ctlRangeEl.textContent = `${formatRate(lrMin)}..${formatRate(lrMax)}`;
    if (run1SubEl) run1SubEl.textContent = `lr ${pRate} · ${data.parentStepSec.toFixed(3)} s/step`;
    if (sTitle1El) sTitle1El.textContent = `${RUN_PARENT_ID} · lr ${pRate}`;
    if (sTitle2El) sTitle2El.textContent = `${RUN_FORK_ID} · lr ${fRate}`;
    if (sampleMetaEl && bundle.sample) {
      sampleMetaEl.textContent = `seed ${bundle.sample.seed} · ${bundle.sample.steps} steps`;
    }
    if (normMetaEl) {
      normMetaEl.textContent = `LoRA ${data.groups.length} attn`;
    }
    if (photoCapEl && bundle.caption) {
      photoCapEl.textContent = `"${bundle.caption}"`;
    }
    const endStep = data.parent.end || data.parent.step[data.parent.step.length - 1];
    const winStart = Math.max(1, endStep - 99);
    if (resLossWrap1El) {
      resLossWrap1El.innerHTML = `mean loss ${winStart}–${endStep}: <b>${data.parentMeanLossLast100.toFixed(4)}</b>`;
    }
    if (resNorm1El) resNorm1El.textContent = data.parentFinalNorm.toFixed(1);
    if (resLossWrap2El) {
      resLossWrap2El.innerHTML = `mean loss ${winStart}–${endStep}: <b>${data.forkMeanLossLast100.toFixed(4)}</b>`;
    }
    if (resNorm2El) resNorm2El.textContent = data.forkFinalNorm.toFixed(1);

    const rows = data.groups.length || 32;
    offParent = makeOffscreen(data.parent.norms.length, rows);
    offParentImg = offParent.ctx ? offParent.ctx.createImageData(data.parent.norms.length, rows) : null;
    offFork = makeOffscreen(data.fork.norms.length, rows);
    offForkImg = offFork.ctx ? offFork.ctx.createImageData(data.fork.norms.length, rows) : null;
  }

  // ---- DOM State Update ----

  function updateDom() {
    const forkAt = data ? data.forkAt : 800;
    const step = state.step;
    const forkRunning = state.run2Visible && state.run2State !== 'starting';
    const dualActive = forkRunning && state.dualBlend >= 0.05;
    const showDualSources = forkRunning && state.dualBlend >= 0.1;
    const showResult = state.resultBlend > 0.02;
    const parentLrText = data ? formatRate(data.parentLr) : '--';
    const forkLrText = data ? formatRate(data.forkLr) : '--';
    const parentSecText = data ? `${data.parentStepSec.toFixed(3)} s/step` : '-- s/step';
    const forkSecText = data ? `${data.forkStepSec.toFixed(3)} s/step` : '-- s/step';

    // 1. Top Run Controls Bar
    const attachedToFork = forkRunning;
    const ctlRunState = attachedToFork ? state.run2State : state.run1State;
    const ctlText = `${ctlRunState} · step ${step}`;
    memo('ctlStateText', ctlText, (t) => { ctlStateEl.textContent = t; });
    memo('ctlStateAttr', ctlRunState, (s) => { ctlStateEl.dataset.state = s; });

    const pauseLabel = ctlRunState === 'paused' ? 'Resume' : 'Pause';
    const ctlDisabled = ctlRunState === 'exited';
    const pausePressing = state.pausePress > 0.35;
    const pauseAriaPressed = pausePressing || ctlRunState === 'paused';
    memo('pauseLabel', pauseLabel, (t) => { pauseBtn.textContent = t; });
    memo('pausePress', pausePressing, (on) => { pauseBtn.classList.toggle('is-pressing', on); });
    memo('pauseAriaPressed', pauseAriaPressed, (on) => {
      pauseBtn.setAttribute('aria-pressed', on ? 'true' : 'false');
    });
    memo('ctlDis', ctlDisabled, (dis) => {
      pauseBtn.classList.toggle('is-disabled', dis);
      pauseBtn.setAttribute('aria-disabled', dis ? 'true' : 'false');
      stepBtn.classList.toggle('is-disabled', dis);
      stepBtn.setAttribute('aria-disabled', dis ? 'true' : 'false');
    });

    memo('ctlLr', attachedToFork ? forkLrText : parentLrText, (t) => { ctlLrEl.textContent = t; });
    memo('pace', attachedToFork ? forkSecText : parentSecText, (t) => { paceEl.textContent = t; });

    // 2. Runs Panel
    const r1Text = `${state.run1State} · step ${step}`;
    memo('r1Text', r1Text, (t) => { run1StateEl.textContent = t; });
    memo('r1State', state.run1State, (s) => {
      run1StateEl.dataset.state = s;
      const done = s === 'exited';
      forkBtn.hidden = done;
      stop1Btn.hidden = done;
      exit1El.hidden = !done;
    });
    const forkLit = state.forkFormOpen || state.reviewCardOpen;
    const forkPressing = state.forkBtnPress > 0.35;
    memo('forkLit', forkLit, (on) => { forkBtn.classList.toggle('is-active', on); });
    memo('forkPress', forkPressing, (on) => { forkBtn.classList.toggle('is-pressing', on); });

    memo('r2Vis', state.run2Visible, (vis) => { run2Row.hidden = !vis; });
    const r2Anim = state.reduced ? '1' : state.run2Blend.toFixed(3);
    memo('r2Anim', state.run2Visible ? r2Anim : 'off', (v) => {
      if (v === 'off' || Number(v) >= 0.999) {
        run2Row.style.opacity = '';
        run2Row.style.transform = '';
      } else {
        const b = Number(v);
        run2Row.style.opacity = v;
        run2Row.style.transform = `translate3d(0, ${((1 - b) * -6).toFixed(2)}px, 0)`;
      }
    });
    if (state.run2Visible) {
      const r2Step = Math.max(forkAt, step);
      const r2Text = state.run2State === 'starting' ? 'starting' : `${state.run2State} · step ${r2Step}`;
      memo('r2Text', r2Text, (t) => { run2StateEl.textContent = t; });
      memo('r2State', state.run2State, (s) => {
        run2StateEl.dataset.state = s;
        const done = s === 'exited';
        fork2Btn.hidden = s !== 'running' && s !== 'paused';
        stop2Btn.hidden = done;
        exit2El.hidden = !done;
      });
      const r2Sub = state.run2State === 'starting'
        ? `parent ${RUN_PARENT_ID} · lr ${forkLrText}`
        : `parent ${RUN_PARENT_ID} · lr ${forkLrText} · ${forkSecText}`;
      memo('r2Sub', r2Sub, (t) => { run2SubEl.textContent = t; });
    }

    // Fork parameter bar
    memo('ffOpen', state.forkFormOpen, (open) => { forkFormEl.hidden = !open; });
    const ffAnim = state.reduced ? '1' : state.forkFormBlend.toFixed(3);
    memo('ffAnim', state.forkFormOpen ? ffAnim : 'off', (v) => {
      if (v === 'off' || Number(v) >= 0.999) {
        forkFormEl.style.opacity = '';
        forkFormEl.style.transform = '';
      } else {
        const b = Number(v);
        forkFormEl.style.opacity = v;
        forkFormEl.style.transform = `translate3d(0, ${((1 - b) * -6).toFixed(2)}px, 0)`;
      }
    });
    if (state.forkFormOpen) {
      const frac = clamp01((state.forkLrLog - LR_LOG_MIN) / (LR_LOG_MAX - LR_LOG_MIN));
      const pct = (frac * 100).toFixed(2);
      memo('lrPct', pct, (p) => {
        lrFillEl.style.width = `${p}%`;
        lrThumbEl.style.left = `${p}%`;
      });
      memo('lrVal', formatSciLr(state.forkLrLog), (t) => { lrValEl.textContent = t; });
    }

    // Review card
    memo('rvOpen', state.reviewCardOpen, (open) => { reviewCardEl.hidden = !open; });
    const rvAnim = state.reduced ? '1' : state.reviewCardBlend.toFixed(3);
    memo('rvAnim', state.reviewCardOpen ? rvAnim : 'off', (v) => {
      if (v === 'off' || Number(v) >= 0.999) {
        reviewCardEl.style.opacity = '';
        reviewCardEl.style.transform = '';
      } else {
        const b = Number(v);
        reviewCardEl.style.opacity = v;
        reviewCardEl.style.transform = `translate3d(0, ${((1 - b) * -6).toFixed(2)}px, 0)`;
      }
    });
    if (state.reviewCardOpen) {
      const decLr = formatDecimalLr(state.forkLrLog);
      // The exact sentence that the app's review card shows for run.fork (run_card_text in
      // src/builder/session/runner_commands.cpp): a fork from the runs panel names no step.
      const rvText = `Fork the run ${RUN_PARENT_ID} at its next checkpoint, with the parameters lr=${decLr}. The fork runs ${SCRIPT_NAME} as Python code beside its parent.`;
      memo('rvText', rvText, (t) => { reviewTextEl.textContent = t; });
      memo('appPress', state.approvePress > 0.35, (on) => {
        approveBtn.classList.toggle('is-pressing', on);
      });
    }

    // 3. Sample Panel DOM
    memo('dualAttr', dualActive ? '1' : '0', (d) => {
      sampleBodyEl.dataset.dual = d;
      sCard2.hidden = d !== '1';
    });
    if (dualActive) {
      const k = clamp01((state.dualBlend - 0.05) / 0.95);
      const op = (0.12 + 0.88 * k).toFixed(3);
      const sc = (0.97 + 0.03 * k).toFixed(4);
      memo('sCard2Op', `${op}|${sc}`, () => {
        sCard2.style.opacity = k >= 0.999 ? '' : op;
        sCard2.style.transform = k >= 0.999 ? '' : `scale(${sc})`;
      });
    }

    const pSampleStep = data
      ? data.parent.sample_step[clamp(Math.floor(step / 50), 0, data.parent.sample_step.length - 1)]
      : Math.floor(step / 50) * 50;
    const sStep1Text = dualActive ? `step ${pSampleStep}` : `sample step ${pSampleStep}`;
    memo('sStep1', sStep1Text, (t) => { sStep1El.textContent = t; });

    if (dualActive) {
      const fIdx = clamp(Math.floor((Math.max(forkAt, step) - forkAt) / 50), 0, data ? data.fork.sample_step.length - 1 : 32);
      const fSampleStep = data ? data.fork.sample_step[fIdx] : forkAt + fIdx * 50;
      memo('sStep2', `step ${fSampleStep}`, (t) => { sStep2El.textContent = t; });
    }

    memo('resVis', showResult, (vis) => {
      res1El.hidden = !vis;
      res2El.hidden = !vis;
    });
    if (showResult) {
      const rb = clamp01(state.resultBlend);
      const rop = rb.toFixed(3);
      memo('resOp', rop, (o) => {
        const y = rb >= 0.999 ? '' : `translate3d(0, ${((1 - rb) * 5).toFixed(2)}px, 0)`;
        res1El.style.opacity = rb >= 0.999 ? '' : o;
        res2El.style.opacity = rb >= 0.999 ? '' : o;
        res1El.style.transform = y;
        res2El.style.transform = y;
      });
    }

    // 4. Loss Panel Header & Legend
    memo('lossDual', showDualSources, (dual) => {
      lossMetaEl.textContent = dual ? 'loss · lr' : 'live:loss · live:lr';
      lossLegendEl.hidden = !dual;
    });

    // 5. Training Photo metadata
    if (data && step >= 1) {
      const pIdx = clamp(step - 1, 0, data.parent.image.length - 1);
      const photoIdx = data.parent.image[pIdx];
      const timestep = data.parent.t[pIdx];
      const photoCount = data.photos.count || 24;
      memo('photoMeta', `${photoIdx}:${timestep}:${photoCount}`, () => {
        photoTMetaEl.textContent = `t = ${timestep}`;
        photoStatEl.textContent = `Photo ${photoIdx + 1} of ${photoCount} · Timestep t = ${timestep}`;
      });
    } else if (data) {
      memo('photoMeta', 'step0', () => {
        photoTMetaEl.textContent = 't = --';
        photoStatEl.textContent = `24 reef photos · step 0`;
      });
    } else {
      memo('photoMeta', 'pending', () => {
        photoTMetaEl.textContent = 't = --';
        photoStatEl.textContent = 'Photo -- · Timestep t = --';
      });
    }
  }

  // ---- Sample & Photo Sprite Drawing ----

  function drawSamples() {
    const forkAt = data ? data.forkAt : 800;
    const step = state.step;
    const dualActive = state.run2Visible && state.run2State !== 'starting' && state.dualBlend >= 0.05;

    if (sCtx1 && sCanvas1) {
      if (!data) {
        if (lastSample1Key !== 'empty') {
          lastSample1Key = 'empty';
          sCtx1.fillStyle = COL_DEEP;
          sCtx1.fillRect(0, 0, sCanvas1.width, sCanvas1.height);
        }
      } else {
        const idx = clamp(Math.floor(step / 50), 0, data.parent.sample_step.length - 1);
        const key = `p:${idx}`;
        if (key !== lastSample1Key) {
          lastSample1Key = key;
          const cols = data.parent.samples.cols;
          const sz = data.parent.samples.size;
          const sx = (idx % cols) * sz;
          const sy = Math.floor(idx / cols) * sz;
          sCtx1.imageSmoothingEnabled = true;
          sCtx1.imageSmoothingQuality = 'high';
          sCtx1.drawImage(data.images.samplesParent, sx, sy, sz, sz, 0, 0, sCanvas1.width, sCanvas1.height);
        }
      }
    }

    if (dualActive && sCtx2 && sCanvas2) {
      if (!data) {
        if (lastSample2Key !== 'empty') {
          lastSample2Key = 'empty';
          sCtx2.fillStyle = COL_DEEP;
          sCtx2.fillRect(0, 0, sCanvas2.width, sCanvas2.height);
        }
      } else {
        const idx = clamp(Math.floor((Math.max(forkAt, step) - forkAt) / 50), 0, data.fork.sample_step.length - 1);
        const key = `f:${idx}`;
        if (key !== lastSample2Key) {
          lastSample2Key = key;
          const cols = data.fork.samples.cols;
          const sz = data.fork.samples.size;
          const sx = (idx % cols) * sz;
          const sy = Math.floor(idx / cols) * sz;
          sCtx2.imageSmoothingEnabled = true;
          sCtx2.imageSmoothingQuality = 'high';
          sCtx2.drawImage(data.images.samplesFork, sx, sy, sz, sz, 0, 0, sCanvas2.width, sCanvas2.height);
        }
      }
    }
  }

  function drawPhoto() {
    if (!photoCtx || !photoCanvas) return;
    if (!data) {
      if (lastPhotoKey !== 'empty') {
        lastPhotoKey = 'empty';
        photoCtx.fillStyle = COL_DEEP;
        photoCtx.fillRect(0, 0, photoCanvas.width, photoCanvas.height);
      }
      return;
    }
    const pIdx = state.step >= 1 ? clamp(state.step - 1, 0, data.parent.image.length - 1) : 0;
    const photoIdx = data.parent.image[pIdx];
    const key = `ph:${photoIdx}`;
    if (key === lastPhotoKey) return;
    lastPhotoKey = key;

    const cols = data.photos.cols || 5;
    const sz = data.photos.size || 160;
    const sx = (photoIdx % cols) * sz;
    const sy = Math.floor(photoIdx / cols) * sz;
    photoCtx.imageSmoothingEnabled = true;
    photoCtx.imageSmoothingQuality = 'high';
    photoCtx.drawImage(data.images.photos, sx, sy, sz, sz, 0, 0, photoCanvas.width, photoCanvas.height);
  }

  // ---- Loss + lr Plot Canvas ----

  function drawLossPlot() {
    if (!lossCanvas || !lossCtx) return;
    const box = sizeCanvasToBox(lossCanvas);
    if (!box) return;
    const { w, h, dpr } = box;
    const forkAt = data ? data.forkAt : 800;
    const step = state.step;
    const dual = state.dualBlend;
    const key = `${w}x${h}@${dpr}|${data ? 1 : 0}|${step}|${dual.toFixed(3)}|${state.run2Visible ? 1 : 0}`;
    if (key === lastLossKey) return;
    lastLossKey = key;

    const ctx = lossCtx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = COL_DEEP;
    ctx.fillRect(0, 0, w, h);

    const compact = h < 115;
    const padL = 34;
    const padR = 10;
    const padT = compact ? 6 : 8;
    const padB = compact ? 14 : 17;
    const plotW = Math.max(20, w - padL - padR);
    const plotH = Math.max(28, h - padT - padB);
    const gapY = compact ? 5 : 7;
    const lossH = Math.max(18, Math.round((plotH - gapY) * 0.71));
    const lrTop = padT + lossH + gapY;
    const lrH = Math.max(12, plotH - lossH - gapY);

    const xMax = 800 + 1600 * dual;
    const xOf = (s) => padL + (s / xMax) * plotW;
    const yLoss = (v) => padT + (1 - clamp01(v)) * lossH;

    const lrLogLo = -4.55;
    const lrLogHi = -2.45;
    const yLr = (logV) => lrTop + (1 - clamp01((logV - lrLogLo) / (lrLogHi - lrLogLo))) * lrH;

    // Upper Loss gridlines and Y ticks (0.0, 0.5, 1.0)
    ctx.font = '9.5px "Plex Mono", ui-monospace, Menlo, monospace';
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'right';
    for (const gv of [0, 0.5, 1]) {
      const gy = Math.round(yLoss(gv)) + 0.5;
      ctx.strokeStyle = gv === 0 ? COL_RULE : COL_RULE_FAINT;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, gy);
      ctx.lineTo(padL + plotW, gy);
      ctx.stroke();
      if (!compact || gv !== 0.5) {
        ctx.fillStyle = COL_FAINT;
        ctx.fillText(gv.toFixed(1), padL - 5, gy);
      }
    }

    // Divider between loss and lr bands
    const divY = Math.round(padT + lossH + gapY * 0.5) + 0.5;
    ctx.strokeStyle = COL_RULE_FAINT;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, divY);
    ctx.lineTo(padL + plotW, divY);
    ctx.stroke();

    // Lower lr gridlines and Y ticks (1e-4, 1e-3)
    const lrY4 = Math.round(yLr(-4)) + 0.5;
    const lrY3 = Math.round(yLr(-3)) + 0.5;
    ctx.strokeStyle = '#22211e';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, lrY4);
    ctx.lineTo(padL + plotW, lrY4);
    ctx.moveTo(padL, lrY3);
    ctx.lineTo(padL + plotW, lrY3);
    ctx.stroke();

    ctx.fillStyle = COL_FAINT;
    ctx.font = '8.5px "Plex Mono", ui-monospace, Menlo, monospace';
    ctx.fillText('1e-3', padL - 5, lrY3);
    ctx.fillText('1e-4', padL - 5, lrY4);

    // Subtle bottom baseline of lr panel
    const botY = Math.round(lrTop + lrH) + 0.5;
    ctx.strokeStyle = COL_RULE;
    ctx.beginPath();
    ctx.moveTo(padL, botY);
    ctx.lineTo(padL + plotW, botY);
    ctx.stroke();

    // Vertical fork checkpoint marker at step 800
    if (step >= forkAt) {
      const fx = Math.round(xOf(forkAt)) + 0.5;
      ctx.save();
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = 'rgba(179, 139, 89, 0.58)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(fx, padT);
      ctx.lineTo(fx, lrTop + lrH);
      ctx.stroke();
      ctx.restore();

      if (plotW > 120) {
        ctx.font = '9px "Plex Mono", ui-monospace, Menlo, monospace';
        ctx.fillStyle = COL_BRONZE;
        ctx.textBaseline = 'top';
        const alignRight = fx > padL + plotW - 48;
        ctx.textAlign = alignRight ? 'right' : 'left';
        ctx.fillText(`fork ${forkAt}`, alignRight ? fx - 4 : fx + 4, padT + 2);
      }
    }

    if (data && step >= 1) {
      const pEnd = Math.min(step, data.parent.loss.length);
      const showForkCurve = state.run2Visible && state.run2State !== 'starting' && dual > 0.01 && step >= forkAt;
      const fEnd = showForkCurve ? Math.min(step, forkAt + data.fork.loss.length - 1) : 0;

      // Clip series traces strictly to the loss plot box
      ctx.save();
      ctx.beginPath();
      ctx.rect(padL, padT, plotW, lossH);
      ctx.clip();

      // 1. Faint raw parent loss
      ctx.strokeStyle = COL_SMALT_RAW;
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let s = 1; s <= pEnd; s += 1) {
        const px = xOf(s);
        const py = yLoss(data.parent.loss[s - 1]);
        if (s === 1) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      // 2. Faint raw fork loss (step s >= forkAt is at index s - forkAt)
      if (showForkCurve) {
        ctx.strokeStyle = COL_VERDIGRIS_RAW;
        ctx.lineWidth = 1;
        ctx.beginPath();
        for (let s = forkAt; s <= fEnd; s += 1) {
          const px = xOf(s);
          const py = yLoss(data.fork.loss[s - forkAt]);
          if (s === forkAt) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
      }

      // 3. Smoothed parent loss
      ctx.strokeStyle = COL_SMALT_LINE;
      ctx.lineWidth = showForkCurve ? 2.3 : 1.8;
      ctx.lineJoin = 'round';
      ctx.beginPath();
      for (let s = 1; s <= pEnd; s += 1) {
        const px = xOf(s);
        const py = yLoss(data.parentSmoothLoss[s - 1]);
        if (s === 1) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      // 4. Smoothed fork loss, branching seamlessly from parent step 799
      if (showForkCurve) {
        ctx.strokeStyle = COL_VERDIGRIS_LINE;
        ctx.lineWidth = 1.6;
        ctx.lineJoin = 'round';
        ctx.beginPath();
        const seedStep = Math.max(1, forkAt - 1);
        ctx.moveTo(xOf(seedStep), yLoss(data.parentSmoothLoss[seedStep - 1]));
        for (let s = forkAt; s <= fEnd; s += 1) {
          ctx.lineTo(xOf(s), yLoss(data.forkSmoothLoss[s - forkAt]));
        }
        ctx.stroke();
      }

      // Current-step indicator dots
      ctx.fillStyle = COL_SMALT_LINE;
      ctx.beginPath();
      ctx.arc(xOf(pEnd), yLoss(data.parentSmoothLoss[pEnd - 1]), 2.5, 0, Math.PI * 2);
      ctx.fill();
      if (showForkCurve) {
        ctx.fillStyle = COL_VERDIGRIS_LINE;
        ctx.beginPath();
        ctx.arc(xOf(fEnd), yLoss(data.forkSmoothLoss[fEnd - forkAt]), 2.3, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();

      // 5. Lower lr step lines
      ctx.save();
      ctx.beginPath();
      ctx.rect(padL, lrTop - 1, plotW + 1, lrH + 2);
      ctx.clip();

      const pLogLr = Math.log10(data.parentLr);
      const pLrY = yLr(pLogLr);
      ctx.strokeStyle = COL_SMALT_LINE;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(xOf(1), pLrY);
      ctx.lineTo(xOf(pEnd), pLrY);
      ctx.stroke();

      if (showForkCurve) {
        const fLogLr = Math.log10(data.forkLr);
        const fLrY = yLr(fLogLr);
        const fx = xOf(forkAt);
        ctx.strokeStyle = COL_VERDIGRIS_LINE;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(fx, pLrY);
        ctx.lineTo(fx, fLrY);
        ctx.lineTo(xOf(fEnd), fLrY);
        ctx.stroke();
      }
      ctx.restore();
    }

    // X-axis step ticks
    const ticks = xMax <= 1050 ? [0, 200, 400, 600, 800] : [0, 800, 1600, 2400];
    ctx.font = '9px "Plex Mono", ui-monospace, Menlo, monospace';
    ctx.textBaseline = 'top';
    const ty = lrTop + lrH + (compact ? 3 : 4);
    for (let i = 0; i < ticks.length; i += 1) {
      const s = ticks[i];
      if (s > xMax + 1) continue;
      const tx = xOf(s);
      ctx.fillStyle = s === forkAt && step >= forkAt ? COL_BRONZE : COL_FAINT;
      ctx.textAlign = i === 0 ? 'left' : (s >= xMax - 2 ? 'right' : 'center');
      ctx.fillText(String(s), tx, ty);
    }
  }

  // ---- Weights Heatmap Canvas (LoRA Update Norms) ----

  function drawGroupAxisLabels(ctx, xRight, topY, bandH) {
    ctx.font = '8.5px "Plex Mono", ui-monospace, Menlo, monospace';
    ctx.fillStyle = COL_FAINT;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    // 32 rows: down (0..11, 12 rows), up (12..29, 18 rows), mid (30..31, 2 rows)
    const yDown = topY + (6 / 32) * bandH;
    const yUp = topY + (21 / 32) * bandH;
    const yMid = topY + (30.5 / 32) * bandH;
    ctx.fillText('down', xRight, yDown);
    ctx.fillText('up', xRight, yUp);
    if (bandH >= 52) {
      ctx.fillText('mid', xRight, yMid);
    }
    const d1 = Math.round(topY + (12 / 32) * bandH) + 0.5;
    const d2 = Math.round(topY + (30 / 32) * bandH) + 0.5;
    return [d1, d2];
  }

  function drawRunBandHeader(ctx, x, y, swatchColor, label, normVal) {
    ctx.fillStyle = swatchColor;
    ctx.fillRect(x, y - 7, 6, 6);
    ctx.font = '9.5px "Plex Mono", ui-monospace, Menlo, monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'alphabetic';
    ctx.fillStyle = COL_SECONDARY;
    ctx.fillText(`${label} · ${normVal.toFixed(1)}`, x + 10, y - 1);
  }

  function drawNormHeatmap() {
    if (!normCanvas || !normCtx) return;
    const box = sizeCanvasToBox(normCanvas);
    if (!box) return;
    const { w, h, dpr } = box;
    const forkAt = data ? data.forkAt : 800;
    const step = state.step;
    const dual = state.dualBlend;
    const snapStep = Math.floor(step / 10) * 10;
    const key = `${w}x${h}@${dpr}|${data ? 1 : 0}|${snapStep}|${dual.toFixed(3)}`;
    if (key === lastNormKey) return;
    lastNormKey = key;

    const ctx = normCtx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = COL_DEEP;
    ctx.fillRect(0, 0, w, h);

    const compact = h < 115;
    const padL = 30;
    const padR = 46;
    const padT = compact ? 14 : 16;
    const padB = compact ? 14 : 17;
    const plotW = Math.max(20, w - padL - padR);
    const plotH = Math.max(28, h - padT - padB);
    const xMax = 800 + 1600 * dual;
    const xOf = (s) => padL + (s / xMax) * plotW;

    const dualMode = state.run2Visible && state.run2State !== 'starting' && dual >= 0.1;
    let vmax = MIN_NORM_VMAX;
    let pSnapIdx = 0;
    let fSnapIdx = -1;
    let pTot = 0;
    let fTot = 0;

    if (data) {
      pSnapIdx = clamp(Math.floor(step / 10), 0, data.parent.norms.length - 1);
      pTot = data.parentTotalNorms[pSnapIdx] || 0;
      let maxCell = data.parentCumMaxCell[pSnapIdx] || 0;
      if (dualMode && step >= forkAt) {
        fSnapIdx = clamp(Math.floor((step - forkAt) / 10), 0, data.fork.norms.length - 1);
        fTot = data.forkTotalNorms[fSnapIdx] || 0;
        if (data.forkCumMaxCell[fSnapIdx] > maxCell) maxCell = data.forkCumMaxCell[fSnapIdx];
      } else if (dualMode) {
        fTot = data.parentTotalNorms[Math.min(80, data.parentTotalNorms.length - 1)] || 0;
      }
      vmax = Math.max(MIN_NORM_VMAX, maxCell);
    }

    // Helper to blit a horizontal slice of an offscreen norm canvas into [dx, dy, dw, dh].
    const blitSlice = (srcCanvas, srcStartCol, srcColCount, dx, dy, dw, dh, alpha = 1) => {
      if (!(srcColCount > 0 && dw > 0 && dh > 0)) return;
      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(srcCanvas, srcStartCol, 0, srcColCount, srcCanvas.height, dx, dy, dw, dh);
      ctx.restore();
    };

    if (data && offParent && offParentImg) {
      fillNormImageData(offParentImg, data.parent.norms, pSnapIdx + 1, vmax);
      offParent.ctx.putImageData(offParentImg, 0, 0);
    }
    if (data && dualMode && fSnapIdx >= 0 && offFork && offForkImg) {
      fillNormImageData(offForkImg, data.fork.norms, fSnapIdx + 1, vmax);
      offFork.ctx.putImageData(offForkImg, 0, 0);
    }

    if (!dualMode) {
      // Single 32-row heatmap (finetune-1)
      drawRunBandHeader(ctx, padL, padT - 2, COL_SMALT_SWATCH, RUN_PARENT_ID, pTot);
      ctx.fillStyle = '#151412';
      ctx.fillRect(padL, padT, plotW, plotH);

      if (data && offParent) {
        const endX = Math.min(padL + plotW, xOf(Math.min(xMax, (pSnapIdx + 1) * 10)));
        blitSlice(offParent.canvas, 0, pSnapIdx + 1, padL, padT, Math.max(1, endX - padL), plotH, 1);
      }

      // Faint group divider lines across the heatmap
      const [d1, d2] = drawGroupAxisLabels(ctx, padL - 5, padT, plotH);
      ctx.strokeStyle = 'rgba(18, 17, 15, 0.55)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, d1);
      ctx.lineTo(padL + plotW, d1);
      ctx.moveTo(padL, d2);
      ctx.lineTo(padL + plotW, d2);
      ctx.stroke();

      ctx.strokeStyle = COL_RULE;
      ctx.lineWidth = 1;
      ctx.strokeRect(Math.round(padL) + 0.5, Math.round(padT) + 0.5, Math.round(plotW), Math.round(plotH));
    } else {
      // Stacked dual 32-row heatmaps (finetune-1 top, finetune-2 bottom)
      const midGap = compact ? 13 : 16;
      const bandH = Math.max(12, Math.floor((plotH - midGap) / 2));
      const topY = padT;
      const botY = padT + bandH + midGap;

      // Top band: finetune-1
      drawRunBandHeader(ctx, padL, topY - 2, COL_SMALT_SWATCH, RUN_PARENT_ID, pTot);
      ctx.fillStyle = '#151412';
      ctx.fillRect(padL, topY, plotW, bandH);
      if (data && offParent) {
        const endX = Math.min(padL + plotW, xOf(Math.min(xMax, (pSnapIdx + 1) * 10)));
        blitSlice(offParent.canvas, 0, pSnapIdx + 1, padL, topY, Math.max(1, endX - padL), bandH, 1);
      }
      const [td1, td2] = drawGroupAxisLabels(ctx, padL - 5, topY, bandH);

      // Bottom band: finetune-2
      drawRunBandHeader(ctx, padL, botY - 2, COL_VERDIGRIS_LINE, RUN_FORK_ID, fTot);
      ctx.fillStyle = '#151412';
      ctx.fillRect(padL, botY, plotW, bandH);
      const forkX = xOf(forkAt);
      if (data && offParent) {
        // Steps 0..790 shared history rendered faint
        const preCols = Math.min(Math.floor(forkAt / 10), pSnapIdx + 1);
        blitSlice(offParent.canvas, 0, preCols, padL, botY, Math.max(0, forkX - padL), bandH, 0.28);
      }
      if (data && offFork && fSnapIdx >= 0) {
        const forkEndStep = Math.min(xMax, forkAt + (fSnapIdx + 1) * 10);
        const endX = Math.min(padL + plotW, xOf(forkEndStep));
        blitSlice(offFork.canvas, 0, fSnapIdx + 1, forkX, botY, Math.max(1, endX - forkX), bandH, 1);
      }
      const [bd1, bd2] = drawGroupAxisLabels(ctx, padL - 5, botY, bandH);

      // Group separator lines inside both bands
      ctx.strokeStyle = 'rgba(18, 17, 15, 0.55)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (const gy of [td1, td2, bd1, bd2]) {
        ctx.moveTo(padL, gy);
        ctx.lineTo(padL + plotW, gy);
      }
      ctx.stroke();

      // Band borders
      ctx.strokeStyle = COL_RULE;
      ctx.lineWidth = 1;
      ctx.strokeRect(Math.round(padL) + 0.5, Math.round(topY) + 0.5, Math.round(plotW), Math.round(bandH));
      ctx.strokeRect(Math.round(padL) + 0.5, Math.round(botY) + 0.5, Math.round(plotW), Math.round(bandH));

      // Vertical bronze fork marker across both bands
      const fx = Math.round(forkX) + 0.5;
      ctx.save();
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = 'rgba(179, 139, 89, 0.72)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(fx, topY);
      ctx.lineTo(fx, topY + bandH);
      ctx.moveTo(fx, botY);
      ctx.lineTo(fx, botY + bandH);
      ctx.stroke();
      ctx.restore();
    }

    // Shared right-hand vertical viridis colorbar
    const barX = Math.round(padL + plotW + 8);
    const barW = 8;
    const barH = dualMode
      ? (Math.max(12, Math.floor((plotH - (compact ? 13 : 16)) / 2)) * 2 + (compact ? 13 : 16))
      : plotH;
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(colorbarCanvas, 0, 0, 1, 256, barX, padT, barW, barH);
    ctx.strokeStyle = COL_RULE;
    ctx.lineWidth = 1;
    ctx.strokeRect(barX + 0.5, Math.round(padT) + 0.5, barW, Math.round(barH));

    ctx.font = '8.5px "Plex Mono", ui-monospace, Menlo, monospace';
    ctx.fillStyle = COL_FAINT;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText(vmax.toFixed(1), barX + barW + 4, padT);
    ctx.textBaseline = 'bottom';
    ctx.fillText('0', barX + barW + 4, padT + barH);

    // Bottom X-axis step ticks
    const ticks = xMax <= 1050 ? [0, 200, 400, 600, 800] : [0, 800, 1600, 2400];
    ctx.font = '9px "Plex Mono", ui-monospace, Menlo, monospace';
    ctx.textBaseline = 'top';
    const ty = padT + barH + (compact ? 3 : 4);
    for (let i = 0; i < ticks.length; i += 1) {
      const s = ticks[i];
      if (s > xMax + 1) continue;
      const tx = xOf(s);
      ctx.fillStyle = s === forkAt && step >= forkAt ? COL_BRONZE : COL_FAINT;
      ctx.textAlign = i === 0 ? 'left' : (s >= xMax - 2 ? 'right' : 'center');
      ctx.fillText(String(s), tx, ty);
    }
  }

  // ---- Scripted Pointer Cursor ----

  function centerInSurface(el) {
    if (!el || el.hidden) return null;
    const sr = surface.getBoundingClientRect();
    const er = el.getBoundingClientRect();
    if (!(sr.width > 0 && sr.height > 0 && er.width > 0 && er.height > 0)) return null;
    const sx = surface.offsetWidth > 0 ? sr.width / surface.offsetWidth : 1;
    const sy = surface.offsetHeight > 0 ? sr.height / surface.offsetHeight : 1;
    return {
      x: (er.left - sr.left) / sx - surface.clientLeft + (er.width / sx) * 0.5,
      y: (er.top - sr.top) / sy - surface.clientTop + (er.height / sy) * 0.5,
    };
  }

  function updateCursor() {
    if (!cursorEl) return;
    const phase = state.cursorPhase;
    if (state.reduced || !phase || phase === 'none') {
      if (lastCursorKey !== 'off') {
        lastCursorKey = 'off';
        cursorEl.style.opacity = '0';
        cursorEl.style.display = 'none';
      }
      return;
    }

    const t = clamp01(state.cursorT);
    const k = ease01(t);
    let x = 0;
    let y = 0;
    let op = 1;
    let sc = 1;

    if (phase === 'to-pause') {
      const dst = centerInSurface(pauseBtn);
      if (!dst) return;
      x = lerp(dst.x + 56, dst.x, k);
      y = lerp(dst.y + 38, dst.y, k);
      op = clamp01(t / 0.25);
      if (state.pausePress > 0.01) {
        const dip = clamp01(state.pausePress);
        y += dip * 1.5;
        sc = 1 - 0.12 * dip;
      }
      lastCursorPos = { x, y };
    } else if (phase === 'to-fork') {
      const dst = centerInSurface(forkBtn);
      if (!dst) return;
      const src = centerInSurface(pauseBtn) || lastCursorPos || { x: dst.x - 36, y: dst.y - 36 };
      x = lerp(src.x, dst.x, k);
      y = lerp(src.y, dst.y, k);
      if (state.forkBtnPress > 0.01) {
        const dip = clamp01(state.forkBtnPress);
        y += dip * 1.5;
        sc = 1 - 0.12 * dip;
      }
      lastCursorPos = { x, y };
    } else if (phase === 'drag-lr') {
      const dst = centerInSurface(lrThumbEl) || centerInSurface(lrTrackEl);
      if (!dst) return;
      const dragStarted = state.forkLrLog > -3.995;
      if (dragStarted || t >= 0.3) {
        x = dst.x;
        y = dst.y;
        sc = 0.94;
      } else {
        const src = centerInSurface(forkBtn) || lastCursorPos || { x: dst.x, y: dst.y - 24 };
        const ak = ease01(t / 0.3);
        x = lerp(src.x, dst.x, ak);
        y = lerp(src.y, dst.y, ak);
      }
      lastCursorPos = { x, y };
    } else if (phase === 'to-approve') {
      const dst = centerInSurface(approveBtn);
      if (!dst) return;
      const src = centerInSurface(lrThumbEl) || centerInSurface(forkBtn) || lastCursorPos || { x: dst.x, y: dst.y - 28 };
      x = lerp(src.x, dst.x, k);
      y = lerp(src.y, dst.y, k);
      if (state.approvePress > 0.01) {
        const dip = clamp01(state.approvePress);
        y += dip * 1.5;
        sc = 1 - 0.12 * dip;
      }
      lastCursorPos = { x, y };
    } else if (phase === 'to-resume') {
      const dst = centerInSurface(pauseBtn);
      if (!dst) return;
      const src = lastCursorPos || { x: dst.x - 16, y: dst.y + 84 };
      x = lerp(src.x, dst.x, k);
      y = lerp(src.y, dst.y, k);
      if (state.pausePress > 0.01) {
        const dip = clamp01(state.pausePress);
        y += dip * 1.5;
        sc = 1 - 0.12 * dip;
      }
      lastCursorPos = { x, y };
    } else if (phase === 'hide') {
      const base = lastCursorPos || centerInSurface(pauseBtn) || centerInSurface(approveBtn) || centerInSurface(forkBtn);
      if (!base) {
        if (lastCursorKey !== 'off') {
          lastCursorKey = 'off';
          cursorEl.style.opacity = '0';
          cursorEl.style.display = 'none';
        }
        return;
      }
      x = base.x + 10 * k;
      y = base.y + 12 * k;
      op = 1 - k;
    } else {
      return;
    }

    if (op <= 0.005) {
      if (lastCursorKey !== 'off') {
        lastCursorKey = 'off';
        cursorEl.style.opacity = '0';
        cursorEl.style.display = 'none';
      }
      return;
    }

    const key = `${x.toFixed(1)}|${y.toFixed(1)}|${op.toFixed(3)}|${sc.toFixed(3)}`;
    if (key === lastCursorKey) return;
    lastCursorKey = key;
    cursorEl.style.display = '';
    cursorEl.style.opacity = op.toFixed(3);
    cursorEl.style.transform = `translate3d(${x.toFixed(1)}px, ${y.toFixed(1)}px, 0) scale(${sc.toFixed(3)})`;
  }

  // ---- Public API ----

  function render() {
    updateDom();
    drawSamples();
    drawPhoto();
    drawLossPlot();
    drawNormHeatmap();
    updateCursor();
  }

  function setData(nextData) {
    data = nextData || null;
    for (const k of Object.keys(domMemo)) delete domMemo[k];
    applyBundleStaticMeta();
    invalidateCanvases();
    render();
  }

  function setState(nextState) {
    const src = nextState || {};
    state = {
      beat: src.beat || DEFAULT_STATE.beat,
      step: clamp(Math.round(Number(src.step) || 0), 0, 2400),
      run1State: src.run1State || DEFAULT_STATE.run1State,
      run2Visible: Boolean(src.run2Visible),
      run2Blend: clamp01(Number.isFinite(Number(src.run2Blend)) ? Number(src.run2Blend) : (src.run2Visible ? 1 : 0)),
      run2State: src.run2State || DEFAULT_STATE.run2State,
      pausePress: clamp01(Number(src.pausePress) || 0),
      forkFormOpen: Boolean(src.forkFormOpen),
      forkFormBlend: clamp01(Number.isFinite(Number(src.forkFormBlend)) ? Number(src.forkFormBlend) : (src.forkFormOpen ? 1 : 0)),
      forkBtnPress: clamp01(Number(src.forkBtnPress) || 0),
      forkLrLog: clamp(
        Number.isFinite(Number(src.forkLrLog)) ? Number(src.forkLrLog) : DEFAULT_STATE.forkLrLog,
        LR_LOG_MIN,
        LR_LOG_MAX,
      ),
      reviewCardOpen: Boolean(src.reviewCardOpen),
      reviewCardBlend: clamp01(Number.isFinite(Number(src.reviewCardBlend)) ? Number(src.reviewCardBlend) : (src.reviewCardOpen ? 1 : 0)),
      approvePress: clamp01(Number(src.approvePress) || 0),
      dualBlend: clamp01(Number(src.dualBlend) || 0),
      resultBlend: clamp01(Number(src.resultBlend) || 0),
      cursorPhase: src.cursorPhase || DEFAULT_STATE.cursorPhase,
      cursorT: clamp01(Number(src.cursorT) || 0),
      reduced: Boolean(src.reduced),
    };
    render();
  }

  function resize() {
    invalidateCanvases();
    render();
  }

  if (options && options.data) {
    setData(options.data);
  } else {
    render();
  }

  return { setData, setState, resize, render };
}
