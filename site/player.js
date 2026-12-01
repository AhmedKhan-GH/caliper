// The demo player. Play Demo in the hero, and play, pause and reset in the header, scroll the page at a steady pace,
// so every scroll-driven panel plays as it does for a reader, without the steps of a mouse wheel. A progress line on
// the header's bottom edge shows how far the page has come, with a marker for each part of the demo. Any scroll by
// the reader (wheel, touch, keys or the scroll bar) pauses the player and leaves the page where the reader took it.

const $ = (sel) => document.querySelector(sel);
const root = document.documentElement;
const head = $('.cal-head');
const line = $('[data-player-line]');
const fill = line && line.querySelector('.pl-fill');
const markBox = line && line.querySelector('.pl-marks');
const playBtn = $('[data-player-play]');
const resetBtn = $('[data-player-reset]');
const nowEl = $('[data-player-now]');
const heroBtn = $('[data-player-start]');

const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
const maxScroll = () => Math.max(1, root.scrollHeight - innerHeight);
const headH = () => (head ? head.offsetHeight : 0);
const docTop = (el) => el.getBoundingClientRect().top + scrollY;

// A part starts where its section meets the header's bottom edge. The fine-tune part starts at 0.54 of the Native
// Workspace's pinned run (FT_SWAP1 in attribution.js); the pinned fraction f of a section with a sticky stage is at
// scroll position top - stick + stageH + f * (sectionHeight - 2 * stageH).
function pinnedAt(section, stageSel, f) {
  const stage = section.querySelector(stageSel);
  if (!stage || getComputedStyle(stage).position !== 'sticky') return docTop(section) - headH();
  const stageH = stage.offsetHeight;
  const stick = parseFloat(getComputedStyle(stage).top) || 0;
  return docTop(section) - stick + stageH + f * Math.max(1, section.offsetHeight - 2 * stageH);
}
const PARTS = [
  { label: 'Python Integration', at: () => docTop($('#integrate')) - headH() },
  { label: 'Model 3D', at: () => docTop($('#model')) - headH() },
  { label: 'Notebook', at: () => docTop($('#notebook')) - headH() },
  { label: 'Native Workspace', at: () => docTop($('#attribution')) - headH() },
  { label: 'Fine-Tune', at: () => pinnedAt($('#attribution'), '.at-stage', 0.54) },
  { label: 'Download', at: () => docTop($('#download')) - headH() },
].filter((part) => { try { return Number.isFinite(part.at()); } catch { return false; } });

let marks = [];
function measure() {
  const max = maxScroll();
  marks = PARTS.map((part) => ({ ...part, y: Math.min(max, Math.max(0, part.at())) }));
  if (!markBox) return;
  if (markBox.childElementCount !== marks.length) {
    markBox.replaceChildren(...marks.map((mark, i) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'pl-mark';
      b.setAttribute('aria-label', `Go to ${mark.label}`);
      const tip = document.createElement('span');
      tip.className = 'pl-tip';
      tip.textContent = mark.label;
      b.append(tip);
      b.addEventListener('click', (e) => { e.stopPropagation(); seek(marks[i].y); });
      return b;
    }));
  }
  marks.forEach((mark, i) => {
    const b = markBox.children[i];
    const x = mark.y / max;
    b.style.left = `clamp(9px, ${(x * 100).toFixed(3)}%, calc(100% - 9px))`;
    b.classList.toggle('is-end', x > 0.88);
    b.classList.toggle('is-start', x < 0.12);
  });
  update();
}

// The progress line, the marks already passed and the name of the current part.
let lastNow = '';
function update() {
  const max = maxScroll();
  const y = scrollY;
  if (fill) fill.style.transform = `scaleX(${Math.min(1, y / max).toFixed(5)})`;
  let current = 'Overview';
  marks.forEach((mark, i) => {
    const past = y >= mark.y - 2;
    if (past) current = mark.label;
    if (markBox && markBox.children[i]) markBox.children[i].classList.toggle('is-past', past);
  });
  if (nowEl && current !== lastNow) { lastNow = current; nowEl.textContent = current; }
}

// Playing: a steady pace of about a quarter of the window per second, with a short hold at each part.
let playing = false, raf = 0, last = 0, pos = 0, written = -1, holdUntil = 0;
const PACE = () => innerHeight * 0.26;
const HOLD_MS = 1200;
const endY = () => (marks.length ? marks[marks.length - 1].y : maxScroll());

function write(y) {
  written = Math.round(y);
  window.scrollTo({ top: y, behavior: 'instant' });
}
function step(now) {
  raf = 0;
  if (!playing) return;
  // A scroll the player did not make means the reader took over.
  if (written >= 0 && Math.abs(scrollY - written) > 3) { setPlaying(false); return; }
  const dt = Math.min(0.05, (now - last) / 1000);
  last = now;
  if (now >= holdUntil) {
    const before = pos;
    pos = Math.min(endY(), pos + PACE() * dt);
    const passed = marks.find((mark) => before < mark.y - 1 && pos >= mark.y - 1);
    if (passed) { pos = passed.y; holdUntil = now + HOLD_MS; }
    write(pos);
    if (pos >= endY() - 0.5) { setPlaying(false); return; }
  }
  raf = requestAnimationFrame(step);
}
function setPlaying(on) {
  if (on === playing) return;
  playing = on;
  if (on) {
    cancelSeek();
    measure();
    pos = scrollY >= endY() - 4 ? 0 : scrollY;
    if (pos === 0 && scrollY !== 0) write(0);
    written = Math.round(pos);
    last = performance.now();
    holdUntil = 0;
    raf = requestAnimationFrame(step);
  } else if (raf) {
    cancelAnimationFrame(raf);
    raf = 0;
  }
  written = on ? written : -1;
  if (playBtn) {
    playBtn.dataset.state = on ? 'pause' : 'play';
    playBtn.setAttribute('aria-label', on ? 'Pause the demo' : 'Play the demo');
    playBtn.setAttribute('aria-pressed', on ? 'true' : 'false');
  }
}

// Seeking: a short eased glide to a part, which keeps playing afterwards if the player was playing.
let seekRaf = 0;
function cancelSeek() { if (seekRaf) { cancelAnimationFrame(seekRaf); seekRaf = 0; } }
function seek(target) {
  const wasPlaying = playing;
  setPlaying(false);
  cancelSeek();
  const from = scrollY;
  const to = Math.min(maxScroll(), Math.max(0, target));
  const ms = Math.min(1400, Math.max(450, Math.abs(to - from) / 6));
  const t0 = performance.now();
  const glide = (now) => {
    const t = Math.min(1, (now - t0) / ms);
    window.scrollTo({ top: from + (to - from) * ease(t), behavior: 'instant' });
    if (t < 1) { seekRaf = requestAnimationFrame(glide); return; }
    seekRaf = 0;
    if (wasPlaying) setPlaying(true);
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
if (resetBtn) resetBtn.addEventListener('click', () => { setPlaying(false); seek(0); });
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

addEventListener('scroll', update, { passive: true });
addEventListener('resize', measure, { passive: true });
addEventListener('load', measure);
if (document.fonts) document.fonts.ready.then(measure);
new ResizeObserver(measure).observe(document.body);
measure();
