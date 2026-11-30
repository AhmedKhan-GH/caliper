// Whole-line scrolling for the simulated panels on the landing page.
// The notebook and the agent log move their content track with a transform. A raw scroll offset
// can stop with a text line half above the top edge or half below the bottom edge, which reads as
// cut-off text. snapOffset moves the offset so that the bottom edge never slices a line, and the
// top edge slices a line only when no offset can satisfy both edges.

const cache = new WeakMap();

// Visual text rows in `track`, as merged [top, bottom] intervals in layout pixels from the
// track's top edge. Rows move only when the text reflows, so they are cached per track size.
function textRows(track) {
  const key = `${track.scrollWidth}|${track.scrollHeight}`;
  const hit = cache.get(track);
  if (hit && hit.key === key) return hit.rows;

  const box = track.getBoundingClientRect();
  const scale = track.offsetHeight > 0 ? box.height / track.offsetHeight : 1;
  const rects = [];
  const walker = document.createTreeWalker(track, NodeFilter.SHOW_TEXT);
  const range = document.createRange();
  for (let n = walker.nextNode(); n; n = walker.nextNode()) {
    if (!n.textContent.trim()) continue;
    range.selectNodeContents(n);
    for (const r of range.getClientRects()) {
      if (r.height > 0) rects.push([(r.top - box.top) / scale, (r.bottom - box.top) / scale]);
    }
  }
  rects.sort((a, b) => a[0] - b[0]);

  // Spans of different sizes on one visual row overlap, so they merge into one row.
  const rows = [];
  for (const r of rects) {
    const last = rows[rows.length - 1];
    if (last && r[0] < last[1]) last[1] = Math.max(last[1], r[1]);
    else rows.push([r[0], r[1]]);
  }
  cache.set(track, { key, rows });
  return rows;
}

function rowAcross(rows, edge) {
  for (const row of rows) {
    if (row[0] < edge - 0.5 && row[1] > edge + 0.5) return row;
  }
  return null;
}

// The scroll offset nearest to `px`, the track's upward shift inside its panel, at which no text
// row crosses the top edge (px) or the bottom edge (px + vh). The search tries the offsets that put
// an edge on a row boundary within a short reach. If none keeps both edges whole, the bottom edge
// stays whole, because the newest content sits there, and the panel's top fade softens the top.
const REACH = 40;

export function snapOffset(track, px, vh, maxScroll) {
  // Rows are measured from the track's top; the edges are measured from the panel's top.
  const o = track.offsetTop;
  const rows = textRows(track).map(([t, b]) => [t + o, b + o]);
  const topClean = (y) => !rowAcross(rows, y);
  const bottomClean = (y) => !rowAcross(rows, y + vh);
  if (topClean(px) && bottomClean(px)) return px;

  // A little blank space past the end of the content is fine; a sliced line is not.
  const limit = maxScroll + REACH / 2;
  const cands = [px];
  for (const [t, b] of rows) {
    for (const c of [t, b, t - vh, b - vh]) {
      if (c >= 0 && c <= limit && Math.abs(c - px) <= REACH) cands.push(c);
    }
  }
  cands.sort((a, b) => Math.abs(a - px) - Math.abs(b - px));
  for (const c of cands) if (topClean(c) && bottomClean(c)) return c;
  for (const c of cands) if (bottomClean(c)) return c;
  return px;
}

// Opens `el` to about `h` pixels of border-box height, for an output area that opens with the
// scroll. The height stops above any text row that does not fit in full. The padding keeps a box
// from closing below a few pixels, so the box stays invisible until its first row fits.
export function openTo(el, h) {
  const rows = textRows(el);
  const row = rowAcross(rows, h);
  const H = row ? row[0] : h;
  const cs = getComputedStyle(el);
  const frame = cs.boxSizing === 'border-box' ? 0
    : parseFloat(cs.paddingTop) + parseFloat(cs.paddingBottom)
      + parseFloat(cs.borderTopWidth) + parseFloat(cs.borderBottomWidth);
  el.style.maxHeight = `${Math.max(0, Math.floor(H - frame))}px`;
  el.style.visibility = rows.length && H < rows[0][1] ? 'hidden' : '';
}
