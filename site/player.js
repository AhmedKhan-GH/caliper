// The demo player. Play Demo in the hero, and play, pause and reset in the header, guide the page down the demo at a
// calm, steady descent speed with a soft start and a soft stop at Download. Each section's own animations supply the
// snappy transitions while the page moves smoothly. A progress line on the header's bottom edge shows how far the page
// has come, with a break in the line at each part of the demo. Any scroll by the reader (wheel, touch, keys or the
// scroll bar) pauses the player and leaves the page where the reader took it. Under prefers-reduced-motion, the player
// steps directly between sections without animated scrolling.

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

// Fast-to-slow ease-out cubic for progress bar seeking.
const easeOut = (t) => 1 - Math.pow(1 - t, 3);
const maxScroll = () => Math.max(1, root.scrollHeight - innerHeight);
// The header is zoomed on a wide screen (site.css), so its height is measured on screen.
const headH = () => (head ? head.getBoundingClientRect().height : 0);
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

// Peaceful steady descent parameters (~67 s total at 1440x900).
const CRUISE_VH_PER_SEC = 0.42;
const START_RAMP_S = 0.9;
const STOP_RAMP_S = 1.6;
const REDUCED_HOLD_MS = 2200;

let marks = [];
let reducedStops = [];

function buildReducedStops() {
  const out = [];
  for (const mark of marks) {
    if (out.length && mark.y <= out[out.length - 1].y + 2) continue;
    out.push({ y: mark.y });
  }
  return out;
}

function measure() {
  const max = maxScroll();
  marks = PARTS.map((part) => ({ ...part, y: clampY(part.at()) }));
  reducedStops = buildReducedStops();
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

// Playing: steady constant cruise speed with a soft sine ramp-in and a C1-smooth ease-out landing at Download.
let playing = false, raf = 0, last = 0, pos = 0, written = -1;
let runElapsed = 0, curSpeed = 0;
let decelActive = false, decelFrom = 0, decelRem = 0, decelDur = 0, decelElapsed = 0;
let reducedIdx = 0, reducedHold = 0;

const cruiseSpeed = () => innerHeight * CRUISE_VH_PER_SEC;
const endY = () => (marks.length ? marks[marks.length - 1].y : maxScroll());

function write(y) {
  const clamped = clampY(y);
  written = Math.round(clamped);
  window.scrollTo({ top: clamped, behavior: 'instant' });
}

function stepReduced(dtMs) {
  reducedHold += dtMs;
  if (reducedHold < REDUCED_HOLD_MS) return;
  reducedHold = 0;
  reducedIdx += 1;
  const target = reducedStops[reducedIdx];
  if (!target) {
    setPlaying(false);
    return;
  }
  write(target.y);
  if (reducedIdx >= reducedStops.length - 1 || target.y >= endY() - 0.5) {
    setPlaying(false);
  }
}

function step(now) {
  raf = 0;
  if (!playing) return;
  // A scroll the player did not make means the reader took over.
  if (written >= 0 && Math.abs(scrollY - written) > 3) { setPlaying(false); return; }
  const dtMs = Math.min(50, Math.max(0, now - last));
  last = now;

  if (reducedMotion.matches) {
    stepReduced(dtMs);
    if (playing) raf = requestAnimationFrame(step);
    return;
  }

  const dt = dtMs / 1000;
  const targetEnd = endY();
  const vCruise = cruiseSpeed();
  const stopDist = 0.5 * vCruise * STOP_RAMP_S;

  if (!decelActive) {
    runElapsed += dt;
    const ramp = runElapsed < START_RAMP_S
      ? 0.5 - 0.5 * Math.cos(Math.PI * (runElapsed / START_RAMP_S))
      : 1;
    curSpeed = vCruise * ramp;
    const rem = targetEnd - pos;
    if (rem <= stopDist) {
      decelActive = true;
      decelFrom = pos;
      decelRem = Math.max(0, rem);
      const entrySpeed = Math.max(vCruise * 0.25, curSpeed);
      decelDur = Math.max(0.45, Math.min(STOP_RAMP_S * 1.25, (2 * decelRem) / entrySpeed));
      decelElapsed = 0;
    } else {
      pos = Math.min(targetEnd, pos + curSpeed * dt);
      write(pos);
    }
  }

  if (decelActive) {
    decelElapsed += dt;
    const u = decelDur > 0 ? Math.min(1, decelElapsed / decelDur) : 1;
    // Quadratic ease-out matches entrySpeed at u = 0 and reaches 0 velocity smoothly at u = 1.
    const k = 1 - (1 - u) * (1 - u);
    pos = decelFrom + decelRem * k;
    write(pos);
    if (u >= 1 || pos >= targetEnd - 0.5) {
      write(targetEnd);
      setPlaying(false);
      return;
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
    let startY = scrollY;
    if (startY >= endY() - 4) {
      startY = 0;
      if (scrollY !== 0) write(0);
    }
    pos = startY;
    written = Math.round(startY);
    runElapsed = 0;
    curSpeed = 0;
    decelActive = false;
    last = performance.now();

    if (reducedMotion.matches) {
      const nextIdx = reducedStops.findIndex((s) => s.y > startY + 2);
      if (nextIdx < 0) {
        playing = false;
        written = -1;
      } else {
        reducedIdx = nextIdx;
        reducedHold = 0;
        write(reducedStops[nextIdx].y);
        if (nextIdx >= reducedStops.length - 1 || reducedStops[nextIdx].y >= endY() - 0.5) {
          playing = false;
          written = -1;
        } else {
          raf = requestAnimationFrame(step);
        }
      }
    } else {
      raf = requestAnimationFrame(step);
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
