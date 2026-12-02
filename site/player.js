// The demo player. Play Demo in the hero, and play, pause and reset in the header, guide the page through the demo
// with fast-to-slow ease-out transitions between visual stops, holding briefly where a reader watches an animation or
// reads output. A progress line on the header's bottom edge shows how far the page has come, with a break in the line
// at each part of the demo. Any scroll by the reader (wheel, touch, keys or the scroll bar) pauses the player and leaves
// the page where the reader took it. Under prefers-reduced-motion, the player steps directly between sections without
// animated scrolling.

const $ = (sel) => document.querySelector(sel);
const root = document.documentElement;
const head = $('.cal-head');
const line = $('[data-player-line]');
const fill = line && line.querySelector('.pl-fill');
const markBox = line && line.querySelector('.pl-marks');
const playBtn = $('[data-player-play]');
const resetBtn = $('[data-player-reset]');
const heroBtn = $('[data-player-start]');
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');

// Fast-to-slow ease-out cubic: launches quickly and decelerates smoothly into each stop.
const easeOut = (t) => 1 - Math.pow(1 - t, 3);
const maxScroll = () => Math.max(1, root.scrollHeight - innerHeight);
const headH = () => (head ? head.offsetHeight : 0);
const docTop = (el) => el.getBoundingClientRect().top + scrollY;
const clampY = (y) => Math.min(maxScroll(), Math.max(0, y));

// Scroll position for pinned fraction f in [0, 1] of a section with a sticky stage.
// Sections whose stage sits directly at the top have leadStages = 0 (#integrate, #model, #notebook).
// #attribution places .at-head-pin (one stage height) ahead of .at-stage, so leadStages = 1.
function pinnedAt(section, stageSel, f, leadStages = 0) {
  if (!section) return NaN;
  const stage = section.querySelector(stageSel);
  if (!stage || getComputedStyle(stage).position !== 'sticky') return docTop(section) - headH();
  const stageH = stage.offsetHeight;
  const stick = parseFloat(getComputedStyle(stage).top) || 0;
  return docTop(section) - stick + leadStages * stageH + f * Math.max(1, section.offsetHeight - 2 * stageH);
}

function sectionTop(id) {
  const el = $(id);
  return el ? docTop(el) - headH() : NaN;
}

function fineTuneTop() {
  const attr = $('#attribution');
  if (!attr) return NaN;
  const stage = attr.querySelector('.at-stage');
  if (stage && getComputedStyle(stage).position === 'sticky') {
    return pinnedAt(attr, '.at-stage', 0.54, 1);
  }
  const ft = attr.querySelector('[data-ft-wrap]');
  if (ft && ft.offsetHeight > 0) return docTop(ft) - headH();
  return docTop(attr) - headH();
}

const PARTS = [
  { label: 'Python Integration', at: () => pinnedAt($('#integrate'), '.editor-stage', 0, 0) },
  { label: 'Model 3D', at: () => pinnedAt($('#model'), '.unet-stage', 0, 0) },
  { label: 'Notebook', at: () => pinnedAt($('#notebook'), '.nb-stage', 0, 0) },
  { label: 'Native Workspace', at: () => pinnedAt($('#attribution'), '.at-stage', 0, 1) },
  { label: 'Fine-Tune', at: fineTuneTop },
  { label: 'Download', at: () => sectionTop('#download') },
].filter((part) => { try { return Number.isFinite(part.at()); } catch { return false; } });

// Choreographed tour stops. Each entry gives the target scroll position, transition duration (ms) into that stop using
// easeOut, and hold duration (ms) at that stop before launching into the next transition.
const WORD_STOPS = [0, 1, 2, 3, 4, 5, 6].map((i) => ({
  at: () => pinnedAt($('#attribution'), '.at-stage', (0.690 + i * 0.043 + (i === 6 ? 0.037 : 0.025)) * 0.505, 1),
  ms: 340,
  hold: i === 6 ? 520 : 340,
}));

const TOUR_STOPS = [
  // 1. Python Integration: window enters and reveals generate.py, types two Caliper lines, saves, runs 50 steps.
  { at: () => pinnedAt($('#integrate'), '.editor-stage', 0.18, 0), ms: 1150, hold: 350 },
  { at: () => pinnedAt($('#integrate'), '.editor-stage', 0.35, 0), ms: 850, hold: 200 },
  { at: () => pinnedAt($('#integrate'), '.editor-stage', 0.618, 0), ms: 1100, hold: 650 },
  { at: () => pinnedAt($('#integrate'), '.editor-stage', 0.97, 0), ms: 1650, hold: 500 },

  // 2. Model 3D: rises over editor, explodes 18 slabs, steps through 51 recorded diffusion evaluations.
  { at: () => pinnedAt($('#model'), '.unet-stage', 0.0, 0), ms: 750, hold: 150 },
  { at: () => pinnedAt($('#model'), '.unet-stage', 0.38, 0), ms: 1150, hold: 350 },
  { at: () => pinnedAt($('#model'), '.unet-stage', 0.95, 0), ms: 2100, hold: 700 },

  // 3. Notebook: rises over U-Net, inserts Caliper lines and widget cell, streams steps 1..24, clicks Pause.
  { at: () => pinnedAt($('#notebook'), '.nb-stage', 0.0, 0), ms: 750, hold: 150 },
  { at: () => pinnedAt($('#notebook'), '.nb-stage', 0.118, 0), ms: 900, hold: 150 },
  { at: () => pinnedAt($('#notebook'), '.nb-stage', 0.232, 0), ms: 1000, hold: 200 },
  { at: () => pinnedAt($('#notebook'), '.nb-stage', 0.365, 0), ms: 1100, hold: 350 },
  { at: () => pinnedAt($('#notebook'), '.nb-stage', 0.742, 0), ms: 1900, hold: 150 },
  { at: () => pinnedAt($('#notebook'), '.nb-stage', 0.84, 0), ms: 800, hold: 750 },

  // 4. Native Workspace (Word Attribution): rises over Notebook, asks question, streams agent log, commits and expands
  //    3D Word Attribution, runs 51 evaluations, and steps crisply through all 7 prompt words.
  { at: () => pinnedAt($('#attribution'), '.at-stage', 0.0, 1), ms: 850, hold: 150 },
  { at: () => pinnedAt($('#attribution'), '.at-stage', 0.032, 1), ms: 900, hold: 250 },
  { at: () => pinnedAt($('#attribution'), '.at-stage', 0.195, 1), ms: 2000, hold: 400 },
  { at: () => pinnedAt($('#attribution'), '.at-stage', 0.255, 1), ms: 1250, hold: 200 },
  { at: () => pinnedAt($('#attribution'), '.at-stage', 0.345, 1), ms: 1850, hold: 400 },
  ...WORD_STOPS,

  // 5. Native Workspace (Fine-Tune and Fork): transitions window to finetune.py, trains to step 800, pauses and forks
  //    with lr = 1e-3, approves and resumes dual runs to step 2400.
  { at: () => pinnedAt($('#attribution'), '.at-stage', 0.544, 1), ms: 650, hold: 200 },
  { at: () => pinnedAt($('#attribution'), '.at-stage', 0.685, 1), ms: 1750, hold: 200 },
  { at: () => pinnedAt($('#attribution'), '.at-stage', 0.752, 1), ms: 1400, hold: 450 },
  { at: () => pinnedAt($('#attribution'), '.at-stage', 0.806, 1), ms: 1200, hold: 250 },
  { at: () => pinnedAt($('#attribution'), '.at-stage', 0.968, 1), ms: 2000, hold: 900 },

  // 6. Download: sweeps past the finished workspace and settles at the Download section.
  { at: () => sectionTop('#download'), ms: 950, hold: 0 },
];

const REDUCED_HOLD_MS = 2200;

let marks = [];
let stops = [];

function buildStops() {
  const source = reducedMotion.matches
    ? PARTS.map((part, i) => ({ at: part.at, ms: 0, hold: i === PARTS.length - 1 ? 0 : REDUCED_HOLD_MS }))
    : TOUR_STOPS;
  const raw = [];
  for (const item of source) {
    let y;
    try { y = item.at(); } catch { continue; }
    if (!Number.isFinite(y)) continue;
    raw.push({ y: clampY(y), ms: item.ms, hold: item.hold });
  }
  // Collapse consecutive stops that land on the same scroll position (for example when sticky pins are disabled).
  const out = [];
  for (const item of raw) {
    if (out.length && item.y <= out[out.length - 1].y + 2) {
      out[out.length - 1].hold = item.hold;
      continue;
    }
    out.push(item);
  }
  return out;
}

function measure() {
  const max = maxScroll();
  marks = PARTS.map((part) => ({ ...part, y: clampY(part.at()) }));
  stops = buildStops();
  if (markBox) {
    if (markBox.childElementCount !== marks.length) {
      markBox.replaceChildren(...marks.map((mark, i) => {
        const b = document.createElement('button');
        b.type = 'button';
        b.className = 'pl-mark';
        b.setAttribute('aria-label', `Go to ${mark.label}`);
        b.addEventListener('click', (e) => { e.stopPropagation(); seek(marks[i].y); });
        return b;
      }));
    }
    marks.forEach((mark, i) => {
      const b = markBox.children[i];
      const x = mark.y / max;
      b.style.left = `clamp(9px, ${(x * 100).toFixed(3)}%, calc(100% - 9px))`;
    });
  }
  update();
}

// The progress line.
function update() {
  if (fill) fill.style.transform = `scaleX(${Math.min(1, scrollY / maxScroll()).toFixed(5)})`;
}

// Playing: fast-to-slow ease-out transitions between stops, with targeted holds at reading and animation beats.
let playing = false, raf = 0, last = 0, written = -1;
let stopIdx = 0, phase = 'move';
let segFrom = 0, segDur = 0, segElapsed = 0, holdElapsed = 0;

const endY = () => (stops.length ? stops[stops.length - 1].y : (marks.length ? marks[marks.length - 1].y : maxScroll()));

function write(y) {
  const clamped = clampY(y);
  written = Math.round(clamped);
  window.scrollTo({ top: clamped, behavior: 'instant' });
}

function beginSegment(idx, fromY) {
  stopIdx = idx;
  const target = stops[idx];
  if (!target) { setPlaying(false); return; }
  if (reducedMotion.matches || target.ms <= 0) {
    write(target.y);
    if (idx >= stops.length - 1 || target.y >= endY() - 0.5) {
      setPlaying(false);
      return;
    }
    phase = 'hold';
    holdElapsed = 0;
    return;
  }
  const prevY = idx > 0 ? stops[idx - 1].y : 0;
  const fullSpan = Math.max(1, target.y - prevY);
  const remSpan = Math.max(0, target.y - fromY);
  const frac = Math.min(1, remSpan / fullSpan);
  segFrom = fromY;
  segDur = Math.max(220, target.ms * Math.max(0.35, Math.sqrt(frac)));
  segElapsed = 0;
  phase = 'move';
}

function step(now) {
  raf = 0;
  if (!playing) return;
  // A scroll the player did not make means the reader took over.
  if (written >= 0 && Math.abs(scrollY - written) > 3) { setPlaying(false); return; }
  const dtMs = Math.min(50, Math.max(0, now - last));
  last = now;

  const target = stops[stopIdx];
  if (!target) { setPlaying(false); return; }

  if (phase === 'move') {
    segElapsed += dtMs;
    const t = segDur > 0 ? Math.min(1, segElapsed / segDur) : 1;
    const y = segFrom + (target.y - segFrom) * easeOut(t);
    write(y);
    if (t >= 1) {
      if (stopIdx >= stops.length - 1 || target.y >= endY() - 0.5) {
        setPlaying(false);
        return;
      }
      if (target.hold > 0) {
        phase = 'hold';
        holdElapsed = 0;
      } else {
        beginSegment(stopIdx + 1, target.y);
        if (!playing) return;
      }
    }
  } else {
    holdElapsed += dtMs;
    if (holdElapsed >= target.hold) {
      beginSegment(stopIdx + 1, scrollY);
      if (!playing) return;
    }
  }
  raf = requestAnimationFrame(step);
}

function setPlaying(on) {
  if (on === playing) return;
  playing = on;
  if (on) {
    cancelSeek();
    measure();
    if (!stops.length) { playing = false; return; }
    let startY = scrollY;
    if (startY >= endY() - 4) {
      startY = 0;
      if (scrollY !== 0) write(0);
    }
    written = Math.round(startY);
    const nextIdx = stops.findIndex((s) => s.y > startY + 2);
    if (nextIdx < 0) {
      playing = false;
      written = -1;
    } else {
      last = performance.now();
      beginSegment(nextIdx, startY);
      if (playing) raf = requestAnimationFrame(step);
    }
  } else if (raf) {
    cancelAnimationFrame(raf);
    raf = 0;
  }
  written = playing ? written : -1;
  if (playBtn) {
    playBtn.dataset.state = playing ? 'pause' : 'play';
    playBtn.setAttribute('aria-label', playing ? 'Pause the demo' : 'Play the demo');
    playBtn.setAttribute('aria-pressed', playing ? 'true' : 'false');
  }
}

// Seeking: a quick fast-to-slow glide to a part (instant under prefers-reduced-motion),
// continuing playback afterwards if the player was playing and did not land at the end.
let seekRaf = 0;
function cancelSeek() { if (seekRaf) { cancelAnimationFrame(seekRaf); seekRaf = 0; } }
function seek(target) {
  const wasPlaying = playing;
  setPlaying(false);
  cancelSeek();
  const from = scrollY;
  const to = clampY(target);
  if (reducedMotion.matches || Math.abs(to - from) < 2) {
    window.scrollTo({ top: to, behavior: 'instant' });
    if (wasPlaying && to < endY() - 4) setPlaying(true);
    return;
  }
  const ms = Math.min(900, Math.max(320, Math.abs(to - from) / 9));
  let elapsed = 0;
  let prev = performance.now();
  const glide = (now) => {
    elapsed += Math.min(50, Math.max(0, now - prev));
    prev = now;
    const t = Math.min(1, elapsed / ms);
    window.scrollTo({ top: from + (to - from) * easeOut(t), behavior: 'instant' });
    if (t < 1) { seekRaf = requestAnimationFrame(glide); return; }
    seekRaf = 0;
    if (wasPlaying && to < endY() - 4) setPlaying(true);
  };
  seekRaf = requestAnimationFrame(glide);
}

// A wheel, touch or scrolling key from the reader pauses the player and stops a glide.
const SCROLL_KEYS = new Set(['ArrowUp', 'ArrowDown', 'PageUp', 'PageDown', 'Home', 'End', ' ']);
const takeOver = () => { cancelSeek(); setPlaying(false); };
addEventListener('wheel', takeOver, { passive: true });
addEventListener('touchstart', takeOver, { passive: true });
addEventListener('keydown', (e) => {
  if (SCROLL_KEYS.has(e.key) && !(e.target instanceof HTMLButtonElement)) takeOver();
});

if (playBtn) playBtn.addEventListener('click', () => setPlaying(!playing));
// Restart jumps straight to the top instead of gliding back up through every animation, and keeps playing if the
// demo was playing.
if (resetBtn) resetBtn.addEventListener('click', () => {
  const wasPlaying = playing;
  cancelSeek();
  setPlaying(false);
  window.scrollTo({ top: 0, behavior: 'instant' });
  if (wasPlaying) setPlaying(true);
});
if (heroBtn) heroBtn.addEventListener('click', () => setPlaying(true));
if (line) {
  line.addEventListener('click', (e) => {
    const r = line.getBoundingClientRect();
    seek(((e.clientX - r.left) / Math.max(1, r.width)) * maxScroll());
  });
}
// Links to the Download section jump straight there, with no glide through the demo.
document.querySelectorAll('a[href="#download"]').forEach((a) => a.addEventListener('click', (e) => {
  const target = marks.find((mark) => mark.label === 'Download');
  if (!target) return;
  e.preventDefault();
  cancelSeek();
  setPlaying(false);
  window.scrollTo({ top: target.y, behavior: 'instant' });
  history.replaceState(null, '', '#download');
}));

// Copy buttons beside the install commands.
document.querySelectorAll('[data-copy]').forEach((button) => button.addEventListener('click', async () => {
  const code = button.parentElement.querySelector('code');
  if (!code) return;
  try {
    await navigator.clipboard.writeText(code.textContent.trim());
    button.textContent = 'Copied';
  } catch {
    const range = document.createRange();
    range.selectNodeContents(code);
    const sel = getSelection();
    sel.removeAllRanges();
    sel.addRange(range);
    button.textContent = 'Selected';
  }
  setTimeout(() => { button.textContent = 'Copy'; }, 1600);
}));

const onReducedChange = () => {
  const wasPlaying = playing;
  if (wasPlaying) setPlaying(false);
  measure();
  if (wasPlaying && scrollY < endY() - 4) setPlaying(true);
};
if (reducedMotion.addEventListener) reducedMotion.addEventListener('change', onReducedChange);
else if (reducedMotion.addListener) reducedMotion.addListener(onReducedChange);

addEventListener('scroll', update, { passive: true });
addEventListener('resize', measure, { passive: true });
addEventListener('load', measure);
if (document.fonts) document.fonts.ready.then(measure);
new ResizeObserver(measure).observe(document.body);
measure();
