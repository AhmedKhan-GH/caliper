#!/usr/bin/env python3
"""Build the docs animations from their recorded traces, and encode their renders.

    python docs/assets/animations/build.py                      # both compositions from the traces
    npx --yes hyperframes@0.10.4 render docs/assets/animations/<name> --format png-sequence -o <frames>
    python docs/assets/animations/build.py --encode <name> <frames>

`<name>` is `zero-copy-handoff` or `snapshot-ring`. Each folder holds the recorder (`record.py`), its trace
(`trace.json`) and the HyperFrames composition that this script writes (`index.html`). The composition draws every
number, label and time from the trace: one `renderAt(t)` function sets the frame for the time `t`, as the HyperFrames
seek protocol asks. The encode step writes `<name>.mp4` (H.264), `<name>.webm` (VP9) and `<name>.png` (the poster)
next to this script.

The stage boxes of the zero-copy composition name their source lines through the resolver of
`scripts/site_frame_traces.py`, found by their text in the commit that the trace records.
"""
from __future__ import annotations

import argparse
import html
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from site_frame_traces import resolve  # noqa: E402

W, H, FPS = 1600, 900, 30
FONT = "IBMPlexSansCondensed-Regular.ttf"
# The docs theme's palette: two grounds, parchment, and bronze as the only accent.
GROUND, PANEL, INK, BRONZE = "#12110f", "#181715", "#e8e0d0", "#b38b59"

PAGE = """<!doctype html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width={W}, height={H}" />
    <title>{title}</title>
    <style>
      @font-face {{
        font-family: "IBM Plex Sans Condensed";
        src: url("assets/fonts/{font}") format("truetype");
        font-weight: 400;
      }}
      :root {{
        --ground: {ground};
        --panel: {panel};
        --ink: {ink};
        --bronze: {bronze};
      }}
      * {{ margin: 0; padding: 0; box-sizing: border-box; }}
      html, body {{ width: {W}px; height: {H}px; overflow: hidden; background: var(--ground); }}
      #root {{ position: absolute; inset: 0; background: var(--ground); }}
      svg {{ position: absolute; inset: 0; font-family: "IBM Plex Sans Condensed"; font-variant-numeric: tabular-nums; }}
      text {{ fill: var(--ink); }}
      .dim {{ fill: rgba(232, 224, 208, 0.56); }}
      .rule {{ stroke: rgba(232, 224, 208, 0.2); stroke-width: 1; fill: none; shape-rendering: crispEdges; }}
      .hot {{ stroke: var(--bronze); stroke-width: 2; }}
    </style>
  </head>
  <body>
    <div id="root" data-composition-id="main" data-no-timeline data-start="0" data-duration="{duration}" data-width="{W}" data-height="{H}">
      <svg id="figure" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
{svg}
      </svg>
    </div>
    <script>
      const DATA = {data};
{script}
      window.addEventListener("hf-seek", (e) => renderAt(e.detail.time));
      renderAt(0);
    </script>
  </body>
</html>
"""

# Helpers shared by both compositions' scripts: every visible state is a function of t alone.
JS_HELPERS = """
      const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
      const ramp = (t, a, d) => (d <= 0 ? (t >= a ? 1 : 0) : clamp((t - a) / d, 0, 1));
      const ease = (x) => 1 - Math.pow(1 - x, 3);
      const el = (id) => document.getElementById(id);
      const fmt = (n) => n.toLocaleString("en-US");
"""


def esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def text(x, y, s, size, cls="", anchor="start", ident="", extra=""):
    i = f' id="{ident}"' if ident else ""
    c = f' class="{cls}"' if cls else ""
    return (f'<text{i}{c} x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}"{extra}>'
            f'{esc(s)}</text>')


def duration_label(ms: float) -> str:
    """Microseconds below 1 ms, three significant figures."""
    if ms < 1.0:
        us = ms * 1000.0
        return f"{us:.1f} µs" if us < 100 else f"{us:.0f} µs"
    return f"{ms:.2f} ms"


def write_page(folder: Path, title: str, duration: float, svg: list[str], data: dict, script: str) -> None:
    fonts = folder / "assets" / "fonts"
    fonts.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "site" / "assets" / "fonts" / FONT, fonts / FONT)
    page = PAGE.format(W=W, H=H, title=esc(title), font=FONT, ground=GROUND, panel=PANEL, ink=INK, bronze=BRONZE,
                       duration=duration, svg="\n".join("        " + s for s in svg),
                       data=json.dumps(data, separators=(",", ":")), script=JS_HELPERS + script)
    (folder / "index.html").write_text(page)


# ======================================================================================================================
# Zero-copy handoff
# ======================================================================================================================
def build_zero_copy() -> None:
    folder = HERE / "zero-copy-handoff"
    tr = json.loads((folder / "trace.json").read_text())
    s, m, tensor, route = tr["summary"], tr["machine"], tr["tensor"], tr["route"]
    n = s["step_gpu_ms"]["n"]
    ref = tr["commit"]                           # the Caliper sources that ran
    rec = "docs/assets/animations/zero-copy-handoff/record.py"
    refs = [
        resolve("HEAD", "HEAD", (rec, "opt.step()")),     # the recorder itself, as committed beside its trace
        resolve(ref, ref, ("src/host/embed/embed_views.cpp", "alloc = bridge->import_allocation(src.data, window,")),
        resolve(ref, ref, ("src/host/renderer/metal_renderer.mm",
                           "[enc dispatchThreadgroups:groups threadsPerThreadgroup:tg];", "bool colormap_compute_from(")),
        resolve(ref, ref, ("src/host/renderer/metal_renderer.mm", "ImGui_ImplMetal_RenderDrawData(ImGui::GetDrawData(),",
                           "void canvas_render() override {")),
    ]
    stages = [("Training Step", "GPU · torch's queue", "step_gpu_ms"),
              ("Handoff", "CPU · DLPack and view call", "handoff_ms"),
              ("Colormap Pass", "GPU · Caliper's queue", "gpu_update_ms"),
              ("Frame Draw", "GPU · Caliper's queue", "gpu_frame_ms")]
    tw, th = tensor["texture"]
    out = [f'<rect x="0" y="0" width="{W}" height="{H}" fill="{GROUND}"/>',
           text(64, 74, "Zero-Copy Handoff", 44),
           text(64, 116, f"{tensor['name']} · {tensor['shape'][0]} × {tensor['shape'][1]} float32 on MPS", 26, "dim"),
           text(1536, 74, m["chip"], 26, "dim", "end")]
    bw, gap, by, bh = 350, 24, 146, 176
    xs = [64 + i * (bw + gap) for i in range(4)]
    for i, ((name, where, key), r) in enumerate(zip(stages, refs)):
        x = xs[i]
        out.append(f'<rect id="box{i}" class="rule" x="{x + 0.5}" y="{by + 0.5}" width="{bw - 1}" height="{bh - 1}" '
                   f'fill="{PANEL}"/>')
        out.append(text(x + 20, by + 42, f"{i + 1} {name}", 30))
        out.append(text(x + 20, by + 74, where, 23, "dim"))
        out.append(text(x + 20, by + 104, f"{r['f']}:{r['ln']}", 23, "dim"))
        out.append(text(x + 20, by + 152, duration_label(s[key]["median"]), 40, ident=f"val{i}",
                        extra=' fill-opacity="0"'))
    # The two allocations the stages touch: torch's buffer (stages 1 to 3) and the view's texture (stages 3 and 4).
    buf_y, buf_h = 360, 48
    tex_x, tex_y = xs[2], 448
    shown = W - 64 - tex_x                       # texture columns drawn at 1:1
    out.append(f'<rect class="rule" x="64.5" y="{buf_y + 0.5}" width="{xs[2] + bw - 64 - 1}" height="{buf_h - 1}" '
               f'fill="{PANEL}"/>')
    out.append(text(84, buf_y + 32, f"MTLBuffer · {tensor['bytes']:,} bytes in unified memory", 24))
    out.append(f'<rect class="rule" x="{tex_x + 0.5}" y="{tex_y + 0.5}" width="{shown - 1}" height="{th - 1}" '
               f'fill="{PANEL}"/>')
    out.append(f'<clipPath id="texclip"><rect id="texwipe" x="{tex_x}" y="{tex_y}" width="0" height="{th}"/></clipPath>')
    # The image keeps its 1:1 scale and is cut at the right edge of the frame (slice).
    out.append(f'<image href="assets/{tensor["image"]["file"]}" x="{tex_x}" y="{tex_y}" width="{shown}" height="{th}" '
               f'preserveAspectRatio="xMinYMin slice" clip-path="url(#texclip)" style="image-rendering: pixelated"/>')
    out.append(text(tex_x, tex_y + th + 28, f"MTLTexture readback · {tw} × {th} · columns 0 to {shown - 1} at 1:1",
                    23, "dim"))
    # Connectors from each stage to what it touches, with a word for the access.
    cx = [x + bw // 2 for x in xs]
    links = [(0, by + bh, buf_y, "writes"), (1, by + bh, buf_y, "handle only"), (2, by + bh, buf_y, "reads"),
             (2, buf_y + buf_h, tex_y, "writes"), (3, by + bh, tex_y, "samples")]
    for j, (i, y0, y1, word) in enumerate(links):
        out.append(f'<line id="link{j}" class="rule" x1="{cx[i] + 0.5}" y1="{y0}" x2="{cx[i] + 0.5}" y2="{y1}"/>')
        out.append(text(cx[i] + 12, (y0 + y1) / 2 + 8, word, 23, "dim"))
    # Copy counters over the recorded frames.
    for k, (label, value) in enumerate([("Copies", tr["copies_total"]), ("Bytes Copied", tr["copy_bytes_total"])]):
        x = 64 + k * 260
        out.append(text(x, tex_y + 24, label, 24, "dim"))
        out.append(text(x, tex_y + 88, f"{value:,}", 60))
    out.append(text(64, tex_y + 124, f"Renderer copy counters, {n} frames", 23, "dim"))
    # Time per stage on one linear axis, the 95th percentile in a column at the right.
    ax0, ax1 = 290, 1290
    ms_max = max(1.0, math.ceil(max(s[k]["median"] for *_, k in stages) * 2 + 0.2) / 2)
    scale = (ax1 - ax0) / ms_max
    ty = 652
    out.append(text(64, ty, f"Time per Stage · median of {n} frames", 26))
    out.append(text(1536, ty, "95th percentile", 23, "dim", "end"))
    for i, (name, _, key) in enumerate(stages):
        y = ty + 40 + i * 32
        out.append(text(64, y + 8, name, 24))
        out.append(f'<rect id="bar{i}" x="{ax0}" y="{y - 9}" width="0" height="18" fill="{BRONZE}"/>')
        end = ax0 + s[key]["median"] * scale
        out.append(text(round(end + 12, 1), y + 8, duration_label(s[key]["median"]), 24, ident=f"barv{i}",
                        extra=' fill-opacity="0"'))
        out.append(text(1536, y + 8, duration_label(s[key]["p95"]), 23, "dim", "end", ident=f"barp{i}",
                        extra=' fill-opacity="0"'))
    ay = ty + 40 + 4 * 32 - 12
    out.append(f'<line class="rule" x1="{ax0}" y1="{ay + 0.5}" x2="{ax1}" y2="{ay + 0.5}"/>')
    ticks = int(round(ms_max / 0.5))
    for k in range(ticks + 1):
        v = k * 0.5
        x = ax0 + v * scale
        out.append(f'<line class="rule" x1="{x + 0.5}" y1="{ay - 5}" x2="{x + 0.5}" y2="{ay + 6}"/>')
        out.append(text(x, ay + 27, f"{v:g} ms" if k == ticks else f"{v:g}", 23, "dim", "middle"))
    out.append(text(64, 884, f"Recorded {tr['recorded']} · macOS {m['macos']} · PyTorch {m['torch']} · "
                             f"commit {tr['commit']} · load {tr['load_avg_start'][0]:.1f} · view path {route['path']}",
                    23, "dim"))

    # One stage after the other. Each bar draws over its own median at 1/1000 speed (at least two frames), then
    # the figure holds and returns to its first frame for the loop.
    starts, grow, t = [], [], 0.6
    for _, _, key in stages:
        g = max(s[key]["median"] * 1.0, 2.0 / FPS)
        starts.append(t)
        grow.append(g)
        t += g + (0.7 if key == "step_gpu_ms" else 1.1)
    hold_end = t + 2.6
    duration = round(hold_end + 0.9, 2)
    data = {"starts": starts, "grow": grow, "widths": [s[k]["median"] * scale for *_, k in stages],
            "holdEnd": hold_end, "texW": shown, "linkStage": [i for i, *_ in links]}
    script = """
      function renderAt(t) {
        const back = 1 - ramp(t, DATA.holdEnd, 0.4);          // everything returns to the first frame
        DATA.starts.forEach((s, i) => {
          const g = DATA.grow[i];
          const on = t >= s && t < (DATA.starts[i + 1] ?? DATA.holdEnd);
          el("box" + i).setAttribute("class", on ? "rule hot" : "rule");
          el("bar" + i).setAttribute("width", (DATA.widths[i] * ramp(t, s, g) * back).toFixed(2));
          const shown = (ramp(t, s + g, 0.25) * back).toFixed(3);
          for (const id of ["val", "barv", "barp"]) el(id + i).setAttribute("fill-opacity", shown);
        });
        DATA.linkStage.forEach((i, j) => {
          const on = t >= DATA.starts[i] && t < (DATA.starts[i + 1] ?? DATA.holdEnd);
          el("link" + j).setAttribute("class", on ? "rule hot" : "rule");
        });
        // The colormap pass writes the texture: its readback appears from the left while that stage runs.
        const w = DATA.texW * ease(ramp(t, DATA.starts[2], 0.35)) * back;
        el("texwipe").setAttribute("width", w.toFixed(2));
      }
"""
    write_page(folder, "Zero-Copy Handoff", duration, out, data, script)
    print(f"zero-copy-handoff: {duration} s, stages at {[round(x, 2) for x in starts]}")
    print("zero-copy-handoff facts: " + ", ".join(f"{name} {duration_label(s[k]['median'])} (p95 "
                                                  f"{duration_label(s[k]['p95'])})" for name, _, k in stages)
          + f", copies {tr['copies_total']}, bytes copied {tr['copy_bytes_total']}, {n} frames")


# ======================================================================================================================
# Snapshot ring
# ======================================================================================================================
def ring_window(tr: dict, span_ms: float, after_step: int, min_unread: int) -> tuple[int, int]:
    """The first window of span_ms that starts 2 ms before a viewer read after step after_step and shows at least
    min_unread snapshots that the viewer never read, from their publish to their replacement."""
    read = {r["seq"] for r in tr["reads"]}
    pubs = tr["publishes"]
    unread = [(p["t"], nxt["t"]) for p, nxt in zip(pubs, pubs[1:]) if p["seq"] not in read]
    step_t = next(c["t"] for c in tr["calls"] if c["step"] >= after_step)
    for r in tr["reads"]:
        a = r["t"] - 2_000_000
        if a < step_t:
            continue
        b = a + int(span_ms * 1e6)
        if sum(1 for p, q in unread if a < p and q < b) >= min_unread:
            return a, b
    sys.exit("no window holds enough snapshots that the viewer never read")


def build_ring() -> None:
    folder = HERE / "snapshot-ring"
    tr = json.loads((folder / "trace.json").read_text())
    m = tr["machine"]
    span_ms, slow = 240.0, 60.0
    a, b = ring_window(tr, span_ms, after_step=300, min_unread=2)
    x0, x1 = 300, 1536
    px_ms = (x1 - x0) / span_ms

    def X(t_ns: int) -> float:
        return round(x0 + (t_ns - a) / 1e6 * px_ms, 2)

    read_seqs = {r["seq"] for r in tr["reads"]}
    pubs, reads, calls, offers = tr["publishes"], tr["reads"], tr["calls"], tr["offers"]
    # Spans per slot, in trace time: the GPU copy (take to publish), newest (publish to the next publish), the
    # viewer's claim (its read to its next read).
    spans = {k: [] for k in range(tr["slots"])}
    by_stamp = {p["stamp"]: p for p in pubs}
    for o in offers:
        if o.get("taken") and o.get("stamp") in by_stamp:
            spans[o["slot"]].append(("copy", o["stamp"], by_stamp[o["stamp"]]["t"], 0))
    for p, nxt in zip(pubs, pubs[1:] + [None]):
        end = nxt["t"] if nxt else tr["t_end"]
        spans[p["slot"]].append(("newest" if p["seq"] in read_seqs else "unread", p["t"], end, p["seq"]))
    for r, nxt in zip(reads, reads[1:] + [None]):
        end = nxt["t"] if nxt else tr["t_end"]
        spans[r["slot"]].append(("claim", r["t"], end, r["seq"]))
    # The claims that the recorder saw at each call must agree with the claims derived from the reads.
    agree = total = 0
    for c in calls:
        last = [r for r in reads if r["t"] <= c["t"]]
        if last and c["claims"]:
            total += 1
            agree += last[-1]["slot"] in c["claims"]
    print(f"snapshot-ring: derived claims agree with sampled claims at {agree} of {total} calls")

    # Lanes: the training loop's calls, the three slots (upper band: the producer's state, lower band: the viewer's
    # claim) and the viewer's reads.
    lane_y = {"loop": 148, 0: 224, 1: 298, 2: 372, "viewer": 452}
    lh = 60
    up_y, up_h, lo_y, lo_h = 4, 28, 36, 18
    out = [f'<rect x="0" y="0" width="{W}" height="{H}" fill="{GROUND}"/>',
           text(64, 74, "Snapshot Ring", 44),
           text(64, 116, f"{tr['view']} in the MNIST example, read by a headless caliper-viewer", 26, "dim"),
           text(1536, 74, m["chip"], 26, "dim", "end")]
    out.append(text(64, lane_y["loop"] + 26, "Training", 26))
    out.append(text(64, lane_y["loop"] + 54, "caliper.show per step", 23, "dim"))
    for k in range(tr["slots"]):
        y = lane_y[k]
        out.append(text(64, y + 38, f"Slot {k}", 26))
        out.append(f'<rect class="rule" x="{x0 + 0.5}" y="{y + 0.5}" width="{x1 - x0 - 1}" height="{lh - 1}" '
                   f'fill="{PANEL}"/>')
    vfps = statistics.median(s["fps"] for s in tr["viewer_stats"])
    out.append(text(64, lane_y["viewer"] + 26, "Viewer", 26))
    out.append(text(64, lane_y["viewer"] + 54, f"{vfps:.1f} frames/s", 23, "dim"))
    # Everything recorded goes inside one clip that the playhead opens.
    body = []
    for k, items in spans.items():
        y = lane_y[k]
        for kind, s0, s1, seq in items:
            if s1 <= a or s0 >= b:
                continue
            xa, xb = X(max(s0, a)), X(min(s1, b))
            w = round(max(xb - xa, 1.0), 2)
            if kind == "copy":
                body.append(f'<rect x="{xa}" y="{y + up_y}" width="{w}" height="{up_h}" fill="{INK}" '
                            f'fill-opacity="0.22" stroke="{INK}" stroke-opacity="0.7" stroke-width="1"/>')
            elif kind == "newest":
                body.append(f'<rect x="{xa}" y="{y + up_y}" width="{w}" height="{up_h}" fill="{INK}" '
                            f'fill-opacity="0.62"/>')
            elif kind == "unread":
                body.append(f'<rect x="{xa + 0.5}" y="{y + up_y + 0.5}" width="{max(w - 1, 1)}" height="{up_h - 1}" '
                            f'fill="none" stroke="{INK}" stroke-opacity="0.85" stroke-dasharray="5 4"/>')
                if w >= 76:
                    body.append(text(round(xa + 8, 1), y + up_y + 22, f"seq {seq}", 23, "dim"))
            else:
                body.append(f'<rect x="{xa}" y="{y + lo_y}" width="{w}" height="{lo_h}" fill="{BRONZE}"/>')
    ly = lane_y["loop"]
    for c in calls:
        if a <= c["t"] < b:
            x = X(c["t"])
            if c["due"]:
                body.append(f'<line x1="{x}" y1="{ly + 4}" x2="{x}" y2="{ly + 56}" stroke="{BRONZE}" stroke-width="2"/>')
            else:
                body.append(f'<line x1="{x}" y1="{ly + 20}" x2="{x}" y2="{ly + 40}" stroke="{INK}" '
                            f'stroke-opacity="0.5" stroke-width="1.5"/>')
    for o in offers:
        if a <= o["t"] < b and o.get("taken"):
            x = X(o["t"])
            body.append(f'<line x1="{x}" y1="{ly + 56}" x2="{x}" y2="{lane_y[o["slot"]] + up_y}" stroke="{BRONZE}" '
                        f'stroke-opacity="0.5" stroke-width="1"/>')
    vy = lane_y["viewer"]
    for r in reads:
        if a <= r["t"] < b:
            x = X(r["t"])
            body.append(f'<line x1="{x}" y1="{lane_y[r["slot"]] + lo_y + lo_h}" x2="{x}" y2="{vy + 4}" '
                        f'stroke="{BRONZE}" stroke-width="1"/>')
            body.append(f'<rect x="{x - 1.5}" y="{vy + 4}" width="3" height="52" fill="{BRONZE}"/>')
            if x + 80 < x1:                      # a label that would pass the right edge stays off
                body.append(text(round(x + 8, 1), vy + 26, f"seq {r['seq']}", 23, "dim"))
    out.append(f'<clipPath id="reveal"><rect id="revealrect" x="{x0}" y="{ly - 4}" width="0" '
               f'height="{vy + 64 - ly}"/></clipPath>')
    out.append('<g id="revealed" clip-path="url(#reveal)">')
    out += ["  " + x for x in body]
    out.append("</g>")
    # Time axis and playhead.
    ay = vy + 78
    out.append(f'<line class="rule" x1="{x0}" y1="{ay + 0.5}" x2="{x1}" y2="{ay + 0.5}"/>')
    for k in range(0, int(span_ms) + 1, 20):
        x = x0 + k * px_ms
        out.append(f'<line class="rule" x1="{x + 0.5}" y1="{ay - 5}" x2="{x + 0.5}" y2="{ay + 6}"/>')
        last = k == int(span_ms)
        out.append(text(round(x, 1), ay + 28, f"{k} ms" if last else f"{k}", 23, "dim", "end" if last else "middle"))
    out.append(f'<line id="playhead" x1="{x0}" y1="{ly - 6}" x2="{x0}" y2="{ay}" stroke="{INK}" '
               f'stroke-width="1.5" stroke-opacity="0"/>')
    # Counters at the playhead, counted from the first step of the run.
    cells = [("Step", "step"), ("Rate Limited", "limited"), ("Taken", "taken"), ("Published", "published"),
             ("Read", "read"), ("Never Read", "unread"), ("Dropped", "dropped")]
    for k, (label, key) in enumerate(cells):
        x = 64 + k * 212
        out.append(text(x, 642, label, 24, "dim"))
        out.append(text(x, 700, "", 52, ident=f"n-{key}"))
    # Key.
    kx, ky = 64, 760
    sw = f'width="40" height="20"'
    key_items = [
        (f'<rect x="{kx}" y="{ky - 17}" {sw} fill="{INK}" fill-opacity="0.22" stroke="{INK}" stroke-opacity="0.7"/>',
         "GPU copy pending"),
        (f'<rect x="{kx}" y="{ky - 17}" {sw} fill="{INK}" fill-opacity="0.62"/>', "Newest published"),
        (f'<rect x="{kx + 0.5}" y="{ky - 16.5}" width="39" height="19" fill="none" stroke="{INK}" stroke-opacity="0.85" '
         f'stroke-dasharray="5 4"/>', "Published, never read"),
        (f'<rect x="{kx}" y="{ky - 17}" {sw} fill="{BRONZE}"/>', "Viewer reading"),
        (f'<line x1="{kx + 20}" y1="{ky - 22}" x2="{kx + 20}" y2="{ky + 6}" stroke="{BRONZE}" stroke-width="2"/>',
         "Call that takes a slot"),
        (f'<line x1="{kx + 20}" y1="{ky - 15}" x2="{kx + 20}" y2="{ky - 1}" stroke="{INK}" stroke-opacity="0.5" '
         f'stroke-width="1.5"/>', "Call inside the 60 Hz rate limit"),
    ]
    for k, (shape, label) in enumerate(key_items):
        dx, dy = (k % 3) * 490, (k // 3) * 38
        out.append(f'<g transform="translate({dx},{dy})">{shape}</g>')
        out.append(text(kx + dx + 56, ky + dy, label, 23))
    c = tr["counts"]
    out.append(text(64, 846, f"Recorded {tr['recorded']} · macOS {m['macos']} · PyTorch {m['torch']} · commit "
                             f"{tr['commit']} · load {tr['load_avg_start'][0]:.1f} · shown at 1/{slow:g} speed", 23, "dim"))
    out.append(text(64, 880, f"Whole run of {c['calls']} steps: {c['calls'] - c['offers']} rate limited, "
                             f"{c['taken']} taken, {c['read']} read, {c['published'] - c['read']} never read, "
                             f"{c['dropped']} dropped", 23, "dim"))

    # Counter series: the value of each counter at each event time inside the window, from the run's start.
    def series(times: list[int]) -> list[float]:
        return [round((t - a) / 1e6, 4) for t in sorted(times)]

    first = {
        "step": sum(1 for x in calls if x["t"] < a),
        "limited": sum(1 for x in calls if x["t"] < a and not x["due"]),
        "taken": sum(1 for o in offers if o["t"] < a and o.get("taken")),
        "published": sum(1 for p in pubs if p["t"] < a),
        "read": sum(1 for r in reads if r["t"] < a),
        "unread": sum(1 for p, nxt in zip(pubs, pubs[1:]) if p["seq"] not in read_seqs and nxt["t"] < a),
        "dropped": sum(1 for o in offers if o["t"] < a and o["slot"] is None),
    }
    events = {
        "step": series([x["t"] for x in calls if a <= x["t"] < b]),
        "limited": series([x["t"] for x in calls if a <= x["t"] < b and not x["due"]]),
        "taken": series([o["t"] for o in offers if a <= o["t"] < b and o.get("taken")]),
        "published": series([p["t"] for p in pubs if a <= p["t"] < b]),
        "read": series([r["t"] for r in reads if a <= r["t"] < b]),
        # A published snapshot counts as never read once a newer one replaced it before any read.
        "unread": series([nxt["t"] for p, nxt in zip(pubs, pubs[1:]) if p["seq"] not in read_seqs
                          and a <= nxt["t"] < b]),
        "dropped": series([o["t"] for o in offers if a <= o["t"] < b and o["slot"] is None]),
    }
    lead, sweep = 0.8, span_ms / 1000.0 * slow
    hold_end = lead + sweep + 2.6
    duration = round(hold_end + 0.9, 2)
    data = {"x0": x0, "x1": x1, "spanMs": span_ms, "lead": lead, "sweep": sweep, "holdEnd": hold_end,
            "first": first, "events": events}
    script = """
      const count = (arr, ms) => { let n = 0; for (const v of arr) { if (v <= ms) n++; else break; } return n; };
      function renderAt(t) {
        const f = ramp(t, DATA.lead, DATA.sweep);
        const live = t < DATA.holdEnd + 0.4;                    // after the hold the figure clears for the loop
        const ms = live ? f * DATA.spanMs : 0;
        const x = DATA.x0 + (DATA.x1 - DATA.x0) * f;
        el("revealrect").setAttribute("width", (x - DATA.x0).toFixed(2));
        el("revealed").setAttribute("opacity", (1 - ramp(t, DATA.holdEnd, 0.4)).toFixed(3));
        const ph = el("playhead");
        ph.setAttribute("x1", x.toFixed(2));
        ph.setAttribute("x2", x.toFixed(2));
        ph.setAttribute("stroke-opacity", t >= DATA.lead && t < DATA.lead + DATA.sweep ? "0.9" : "0");
        for (const k of Object.keys(DATA.first)) {
          el("n-" + k).textContent = fmt(DATA.first[k] + count(DATA.events[k], ms));
        }
      }
"""
    write_page(folder, "Snapshot Ring", duration, out, data, script)
    waits = [(by_stamp[o["stamp"]]["t"] - o["stamp"]) / 1e6 for o in offers if o.get("stamp") in by_stamp]
    print(f"snapshot-ring facts: {c['calls']} steps, {c['calls'] - c['offers']} rate limited, {c['taken']} taken, "
          f"{c['read']} read, {c['published'] - c['read']} never read, {c['dropped']} dropped, call to publish median "
          f"{statistics.median(waits):.2f} ms (max {max(waits):.2f}), viewer {vfps:.1f} frames/s")
    win_steps = [x["step"] for x in calls if a <= x["t"] < b]
    print(f"snapshot-ring: {duration} s, window steps {win_steps[0]} to {win_steps[-1]}, "
          f"unread in window {len(events['unread'])}, dropped {len(events['dropped'])}")


# ======================================================================================================================
# Encoding
# ======================================================================================================================
def encode(name: str, frames: Path) -> None:
    """MP4 (H.264, yuv420p, faststart), WebM (VP9) and a PNG poster from a HyperFrames PNG sequence."""
    pngs = sorted(frames.glob("*.png"))
    if not pngs:
        sys.exit(f"no PNG frames in {frames}")
    # The frames are numbered <prefix><zero-padded index>.png.
    prefix, number = re.fullmatch(r"(.*?)(\d+)\.png", pngs[0].name).groups()
    src = ["-framerate", str(FPS), "-start_number", str(int(number)), "-i",
           str(frames / f"{prefix}%0{len(number)}d.png")]
    mp4, webm, poster = HERE / f"{name}.mp4", HERE / f"{name}.webm", HERE / f"{name}.png"
    run = lambda args: subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], check=True)  # noqa: E731
    run([*src, "-c:v", "libx264", "-preset", "veryslow", "-crf", "24", "-tune", "animation", "-pix_fmt", "yuv420p",
         "-g", str(FPS * 4), "-movflags", "+faststart", "-an", str(mp4)])
    run([*src, "-c:v", "libvpx-vp9", "-crf", "36", "-b:v", "0", "-row-mt", "1", "-pix_fmt", "yuv420p",
         "-g", str(FPS * 4), "-an", str(webm)])
    # The poster is the last frame of the hold: every value of the figure on screen.
    poster_frame = {"zero-copy-handoff": 0.82, "snapshot-ring": 0.86}[name]
    shutil.copyfile(pngs[int(len(pngs) * poster_frame)], poster)
    for f in (mp4, webm, poster):
        print(f"{f.name}: {f.stat().st_size / 1024:.0f} KiB")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--encode", nargs=2, metavar=("NAME", "FRAMES"),
                    help="encode a rendered PNG sequence into the MP4, WebM and poster")
    args = ap.parse_args()
    os.chdir(ROOT)                               # the resolver reads files with git show
    if args.encode:
        encode(args.encode[0], Path(args.encode[1]))
        return 0
    build_zero_copy()
    build_ring()
    return 0


if __name__ == "__main__":
    sys.exit(main())
