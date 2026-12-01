#!/usr/bin/env python3
"""Build the live-streaming three-column HyperFrames animation from its recorded trace.

    python docs/assets/animations/snapshot-ring/compose.py

Reads ``trace.json`` in this folder, copies the required fonts from ``site/assets/fonts/`` into
``assets/fonts/``, and writes ``index.html`` with a single deterministic ``renderAt(t)`` driven by
HyperFrames ``hf-seek`` events.
"""
from __future__ import annotations

import html
import json
import math
import re
import shutil
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
FONTS_SRC = ROOT / "site" / "assets" / "fonts"
FONT_FILES = (
    "IBMPlexSansCondensed-Regular.ttf",
    "IBMPlexMono-Regular.woff2",
    "IBMPlexMono-Medium.woff2",
)

W, H, FPS = 1600, 900, 30
SLOW = 200
LEAD_S = 0.6
HOLD_S = 2.0
RESET_S = 0.4

# Current docs Sternbild palette plus teal exclusively for viewer-claimed / frame / negative-diverging state.
OUTER_GROUND = "#181715"
PLATE_FILL = "#12110f"
PLATE_STROKE = "#2c2b28"
NODE_FILL = "#201f1c"
NODE_ACTIVE_FILL = "#2c2a25"
SLOT_FILL = "#232220"
RULE = "#4b4945"
RULE_FAINT = "#2c2b28"
PARCHMENT = "#e8e0d0"
SECONDARY = "#c1baaa"
FAINT = "#8f897c"
BRONZE = "#b38b59"
BRONZE_ACTIVE = "#c49b68"
TEAL = "#3ca99c"
TEAL_ACTIVE = "#5cc7b9"

# 10-class embedding palette harmonious with the dark Sternbild theme.
EMB_PALETTE = (
    "#c49b68",  # 0: bright bronze
    "#3ca99c",  # 1: teal
    "#e8e0d0",  # 2: parchment
    "#d9b88c",  # 3: warm gold
    "#5cc7b9",  # 4: bright teal
    "#9c784c",  # 5: deep bronze
    "#7ca89b",  # 6: muted sage
    "#c9a47a",  # 7: sand
    "#8cbcb2",  # 8: soft seafoam
    "#b8aea0",  # 9: warm stone
)

# Three-column geometry inside the 1600x900 canvas (plate at x=32, y=20, w=1536, h=860).
SLOT_Y = (336, 432, 528)
SLOT_H = 84
SLOT_MID_Y = tuple(y + SLOT_H // 2 for y in SLOT_Y)  # (378, 474, 570)


def esc(s: object) -> str:
    return html.escape(str(s), quote=True)


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def diverging_color(v: float | None, scale: float) -> str:
    """Diverging colormap around 0: negative -> teal #3ca99c, zero -> #2a2925, positive -> bronze #b38b59."""
    if v is None:
        return "#181715"
    u = clamp(v / scale, -1.0, 1.0) if scale > 0 else 0.0
    base = (42, 41, 37)
    end = (179, 139, 89) if u >= 0 else (60, 169, 156)
    t = abs(u)
    r = round(base[0] + (end[0] - base[0]) * t)
    g = round(base[1] + (end[1] - base[1]) * t)
    b = round(base[2] + (end[2] - base[2]) * t)
    return f"#{r:02x}{g:02x}{b:02x}"


def heatmap_grid_svg(ident: str, x: float, y: float, cell: float, gap: float, tile_gap: float,
                     colors: list[str], rows: int = 18, cols: int = 18) -> tuple[str, float, float]:
    """Emit an 18x18 mosaic SVG group with subtle 3x3 convolutional filter grouping gaps."""
    rects = []
    for r in range(rows):
        ry = y + r * (cell + gap) + (r // 3) * tile_gap
        for c in range(cols):
            cx = x + c * (cell + gap) + (c // 3) * tile_gap
            color = colors[r * cols + c]
            rects.append(
                f'<rect x="{cx:.2f}" y="{ry:.2f}" width="{cell:.2f}" height="{cell:.2f}" fill="{color}"/>'
            )
    total_w = cols * cell + (cols - 1) * gap + ((cols - 1) // 3) * tile_gap
    total_h = rows * cell + (rows - 1) * gap + ((rows - 1) // 3) * tile_gap
    return f'<g id="{ident}" class="hm">{"".join(rects)}</g>', total_w, total_h


def parse_conv1_copies(viewer_stats: list[dict]) -> int:
    """Extract total viewer copy count for conv1.filters from the final viewer_stats record."""
    if not viewer_stats:
        return 0
    raw = str(viewer_stats[-1].get("conv1.filters:upd", ""))
    m = re.search(r"copies=(\d+)", raw)
    return int(m.group(1)) if m else 0


def build_ring() -> None:
    trace_path = HERE / "trace.json"
    tr = json.loads(trace_path.read_text())

    win = tr["window"]
    win_a = int(win["t_start"])
    win_b = int(win["t_end"])
    span_ms = float(win["span_ms"])

    rel_ms = lambda t_ns: round((int(t_ns) - win_a) / 1e6, 4)

    sweep_s = round(span_ms / 1000.0 * SLOW, 4)
    hold_end_s = round(LEAD_S + sweep_s + HOLD_S, 4)
    duration_s = round(hold_end_s + RESET_S, 4)

    # Copy font files locally so HyperFrames renders identically offline and in CI.
    fonts_dst = HERE / "assets" / "fonts"
    fonts_dst.mkdir(parents=True, exist_ok=True)
    for fname in FONT_FILES:
        shutil.copyfile(FONTS_SRC / fname, fonts_dst / fname)

    # Slice and normalize real window events.
    calls_win = [
        {
            "t": rel_ms(c["t"]),
            "step": int(c["step"]),
            "due": bool(c["due"]),
            "loss": round(float(c["loss"]), 5),
        }
        for c in tr["calls"]
        if win_a <= c["t"] <= win_b
    ]
    watched_win = [
        {"t": rel_ms(w["t"]), "step": int(w["step"]), "ok": bool(w["ok"])}
        for w in win["watched"]
    ]
    pubs_by_stamp = {int(p["stamp"]): p for p in tr["publishes"]}
    offers_win = []
    for o in tr["offers"]:
        if win_a <= o["t"] <= win_b:
            pub = pubs_by_stamp.get(int(o["stamp"]))
            enq_us = round((int(o["copy_enq_end_ns"]) - int(o["copy_enq_start_ns"])) / 1e3, 1)
            offers_win.append({
                "t": rel_ms(o["t"]),
                "step": int(o["step"]),
                "slot": o["slot"],
                "taken": bool(o.get("taken")),
                "enqStart": rel_ms(o["copy_enq_start_ns"]),
                "enqEnd": rel_ms(o["copy_enq_end_ns"]),
                "enqUs": enq_us,
                "pubT": rel_ms(pub["t"]) if pub else None,
                "pubSeq": int(pub["seq"]) if pub else None,
            })

    pubs_win = [
        {
            "t": rel_ms(p["t"]),
            "slot": int(p["slot"]),
            "seq": int(p["seq"]),
            "step": int(p["step"]),
        }
        for p in tr["publishes"]
        if win_a <= p["t"] <= win_b
    ]
    polls_win = [
        {
            "t": rel_ms(ep["t"]),
            "slot": int(ep["slot"]),
            "done": bool(ep["done"]),
            "thread": str(ep["thread"]),
        }
        for ep in win["event_polls"]
    ]
    hbs_before = [h for h in tr["heartbeats"] if h < win_a]
    prev_hb_ms = rel_ms(hbs_before[-1]) if hbs_before else -20.0
    hbs_win = [rel_ms(h) for h in tr["heartbeats"] if win_a <= h <= win_b]

    reads_before = [r for r in tr["reads"] if r["t"] < win_a]
    prev_read_lat = round(float(reads_before[-1]["latency_ms"]), 2) if reads_before else 0.0
    reads_win = [
        {
            "t": rel_ms(r["t"]),
            "seq": int(r["seq"]),
            "slot": int(r["slot"]),
            "lat": round(float(r["latency_ms"]), 2),
        }
        for r in tr["reads"]
        if win_a <= r["t"] <= win_b
    ]
    unread_repls = [
        {
            "seq": int(u["seq"]),
            "slot": int(u["slot"]),
            "pubT": rel_ms(u["pub_t"]),
            "replacedT": rel_ms(u["replaced_t"]),
            "replacedBy": int(u["replaced_by_seq"]),
        }
        for u in win["unread_replacements"]
    ]

    # Precompute real diverging colors for every conv1.filters snapshot in the window.
    conv1_map: dict[str, dict] = {}
    for snap in win["conv1_filters"]["snapshots"]:
        vmin = float(snap["vmin"])
        vmax = float(snap["vmax"])
        scale = max(abs(vmin), abs(vmax))
        colors = [diverging_color(v, scale) for v in snap["values"]]
        conv1_map[str(snap["seq"])] = {
            "seq": int(snap["seq"]),
            "slot": int(snap["slot"]),
            "step": int(snap["step"]),
            "vmin": round(vmin, 3),
            "vmax": round(vmax, 3),
            "colors": colors,
        }

    # Real fc1.weight.hist snapshots applied by the viewer.
    hist_snaps = []
    for snap in win["fc1_weight_hist"]["snapshots"]:
        rt = snap.get("read_t")
        if rt is not None:
            hist_snaps.append({
                "seq": int(snap["seq"]),
                "readT": rel_ms(rt),
                "bins": [int(x) for x in snap["bins20"]],
            })
    hist_snaps.sort(key=lambda s: s["readT"])

    # Real 48-point 3D embedding snapshots normalized uniformly by bbox.
    emb_snaps = []
    for snap in win["embedding"]["snapshots"]:
        rt = snap.get("read_t")
        if rt is not None:
            xmin, xmax, ymin, ymax, zmin, zmax = [float(x) for x in snap["bbox"]]
            cx = (xmin + xmax) * 0.5
            cy = (ymin + ymax) * 0.5
            cz = (zmin + zmax) * 0.5
            scale = max((xmax - xmin) * 0.5, (ymax - ymin) * 0.5, (zmax - zmin) * 0.5, 1e-6)
            pts = [
                [
                    round((float(p[0]) - cx) / scale, 3),
                    round((float(p[1]) - cy) / scale, 3),
                    round((float(p[2]) - cz) / scale, 3),
                    int(p[3]),
                ]
                for p in snap["points"]
            ]
            emb_snaps.append({
                "seq": int(snap["seq"]),
                "readT": rel_ms(rt),
                "pts": pts,
            })
    emb_snaps.sort(key=lambda s: s["readT"])

    loss_values = [round(float(v), 4) for v in win["loss_series"]["values"]]
    loss_max = round(max(loss_values) * 1.04, 4)

    init_state = win["initial_state"]
    init_slot_seqs = [int(x) for x in init_state["slot_seqs"]]
    init_viewer_seq = int(init_state["viewer_seq"])

    # Whole-run summary values directly from trace.json.
    counts = tr["counts"]
    machine = tr["machine"]
    vfps = statistics.median(float(s["fps"]) for s in tr["viewer_stats"])
    copies = parse_conv1_copies(tr["viewer_stats"])
    run_calls_s = (int(tr["calls"][-1]["t"]) - int(tr["calls"][0]["t"])) / 1e9

    # Build static SVG structure.
    svg: list[str] = []

    def add(line: str) -> None:
        svg.append(line)

    # Outer canvas ground and main plate.
    add(f'<rect x="0" y="0" width="{W}" height="{H}" fill="{OUTER_GROUND}"/>')
    add(f'<rect x="32" y="20" width="1536" height="860" rx="8" fill="{PLATE_FILL}" stroke="{PLATE_STROKE}" stroke-width="1"/>')

    # Arrowhead marker definitions.
    add(
        "<defs>"
        f'<marker id="tip" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
        f'<path d="M0,1 L10,5 L0,9 Z" fill="{FAINT}"/></marker>'
        f'<marker id="tip-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
        f'<path d="M0,1 L10,5 L0,9 Z" fill="{PARCHMENT}"/></marker>'
        f'<marker id="tip-data" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
        f'<path d="M0,1 L10,5 L0,9 Z" fill="{BRONZE}"/></marker>'
        f'<marker id="tip-data-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
        f'<path d="M0,1 L10,5 L0,9 Z" fill="{BRONZE_ACTIVE}"/></marker>'
        f'<marker id="tip-teal" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
        f'<path d="M0,1 L10,5 L0,9 Z" fill="{TEAL_ACTIVE}"/></marker>'
        "</defs>"
    )

    # --------------------------------------------------------------------------------------------------
    # Top Control / Status Bar inside Plate (y=32..76)
    # --------------------------------------------------------------------------------------------------
    add(f'<text x="58" y="47" class="kicker">LIVE SESSION · SNAPSHOT RING</text>')
    add(f'<text x="58" y="68" class="subhead">{esc(tr["view"])} · MNIST on MPS</text>')

    # Play/pause badge (matches .tb-play in playing state).
    add(f'<rect x="464" y="37" width="30" height="30" rx="5" fill="{NODE_FILL}" stroke="{RULE}" stroke-width="1"/>')
    add(f'<rect x="474" y="45" width="3.4" height="14" rx="0.8" fill="{PARCHMENT}"/>')
    add(f'<rect x="481" y="45" width="3.4" height="14" rx="0.8" fill="{PARCHMENT}"/>')

    # Progress scrubber track, fill, and thumb.
    scrub_x, scrub_w, scrub_y = 510, 340, 52
    add(f'<rect x="{scrub_x}" y="{scrub_y - 2}" width="{scrub_w}" height="4" rx="2" fill="#2c2b28"/>')
    add(f'<rect id="scrub-fill" x="{scrub_x}" y="{scrub_y - 2}" width="0" height="4" rx="2" fill="{BRONZE}"/>')
    add(f'<circle id="scrub-thumb" cx="{scrub_x}" cy="{scrub_y}" r="6" fill="{PARCHMENT}" stroke="{BRONZE}" stroke-width="2"/>')

    # Tabular clock readout and speed badge.
    add(f'<text id="t-clock" x="868" y="57" class="mono-md">0.00 ms / {span_ms:.1f} ms</text>')
    add(f'<rect x="1044" y="39" width="96" height="26" rx="4" fill="{NODE_FILL}" stroke="#3a3834" stroke-width="1"/>')
    add(f'<text x="1092" y="56" class="badge-txt" text-anchor="middle">1/{SLOW}× speed</text>')

    # Right provenance line.
    add(
        f'<text x="1542" y="47" class="meta-right" text-anchor="end">'
        f'{esc(machine["chip"])} · PyTorch {esc(machine["torch"])} · measured trace</text>'
    )
    add(
        f'<text x="1542" y="68" class="meta-right-dim" text-anchor="end">'
        f'steps {win["step_start"]}–{win["step_end"]} · {span_ms:.1f} ms replay window</text>'
    )
    add(f'<line x1="58" y1="80" x2="1542" y2="80" stroke="#242320" stroke-width="1"/>')

    # --------------------------------------------------------------------------------------------------
    # Three-Column Outer Containers (y=114..812, headers at y=102)
    # --------------------------------------------------------------------------------------------------
    columns = (
        (58, 456, "TRAINING PROCESS", "Python, torch on MPS"),
        (568, 464, "SHARED MEMORY", "POSIX segments, mode 0600"),
        (1086, 456, "VIEWER PROCESS", "Caliper app or caliper-viewer"),
    )
    for cx, cw, title, sub in columns:
        add(f'<text x="{cx + 18}" y="102" class="col-k">{esc(title)}</text>')
        add(f'<text x="{cx + cw - 18}" y="102" class="col-sub" text-anchor="end">{esc(sub)}</text>')
        add(f'<rect x="{cx}" y="114" width="{cw}" height="698" rx="10" class="pkg"/>')

    # --------------------------------------------------------------------------------------------------
    # Column 1: TRAINING PROCESS (nodes at x=78, w=416)
    # --------------------------------------------------------------------------------------------------
    # n-show: caliper.show(W)
    add('<rect id="n-show" x="78" y="134" width="416" height="100" rx="5" class="blk"/>')
    add('<text x="96" y="162" class="node-title">caliper.show(W)</text>')
    add('<text x="96" y="186" class="node-sub">60 Hz rate limit, then the watcher check</text>')
    add('<rect id="show-pill" x="96" y="198" width="380" height="24" rx="3" class="status-pill"/>')
    add('<text id="t-show-status" x="105" y="214" class="status-mono">waiting for next training step</text>')

    # n-ring: SnapshotRing
    add('<rect id="n-ring" x="78" y="264" width="416" height="92" rx="5" class="blk"/>')
    add('<text x="96" y="292" class="node-title">SnapshotRing</text>')
    add('<text x="96" y="316" class="node-sub">a free slot of three, or the snapshot drops</text>')
    add('<text id="t-ring-status" x="96" y="340" class="status-mono">2 free slots · 0 dropped</text>')

    # n-torch: torch MPS stream + real 18x18 conv1.filters heatmap (hm-train)
    add('<rect id="n-torch" x="78" y="386" width="416" height="148" rx="5" class="blk hot"/>')
    add('<text x="96" y="416" class="node-title">torch MPS stream</text>')
    add('<text x="96" y="444" class="node-sub">slot.copy_(W)</text>')
    add('<text x="96" y="468" class="node-sub">torch.aminmax(W, out=stats)</text>')
    add(f'<text id="t-torch-status" x="96" y="510" class="status-mono">conv1.filters · seq {init_viewer_seq}</text>')
    hm_train_svg, hm_tw, hm_th = heatmap_grid_svg(
        "hm-train", 368.0, 406.0, cell=5.3, gap=0.45, tile_gap=1.4,
        colors=conv1_map[str(init_viewer_seq)]["colors"],
    )
    add(f'<rect x="{368.0 - 3:.1f}" y="{406.0 - 3:.1f}" width="{hm_tw + 6:.1f}" height="{hm_th + 6:.1f}" rx="3" fill="{PLATE_FILL}" stroke="{RULE_FAINT}"/>')
    add(hm_train_svg)

    # n-event: torch.mps.Event
    add('<rect id="n-event" x="78" y="564" width="416" height="114" rx="5" class="blk"/>')
    add('<text x="96" y="593" class="node-title">torch.mps.Event</text>')
    add('<text x="96" y="617" class="node-sub">record(), then a publisher thread</text>')
    add('<text x="96" y="638" class="node-sub">polls query() every 2 ms</text>')
    add('<text id="t-event-status" x="96" y="663" class="status-mono">idle · no copy in flight</text>')

    # Vertical intra-column arrows in Column 1 (x=286)
    for y0, y1 in ((234, 261), (356, 383), (534, 561)):
        add(f'<path d="M 286 {y0} L 286 {y1}" class="arrow" marker-end="url(#tip)"/>')

    # Bottom readouts in Column 1
    add('<line x1="78" y1="704" x2="494" y2="704" stroke="#2c2b28" stroke-width="1"/>')
    add(
        f'<text id="t-step" x="94" y="736" class="step-readout">'
        f'step {init_state["step"]} · loss {float(init_state["loss"]):.3f}</text>'
    )
    add('<text id="t-win-counts1" x="94" y="766" class="win-count-hi">window: 0 calls · 0 rate-limited · 0 published</text>')
    add('<text id="t-win-counts2" x="94" y="790" class="win-count-lo">0 read · 0 replaced unread · 0 dropped</text>')

    # --------------------------------------------------------------------------------------------------
    # Column 2: SHARED MEMORY (nodes at x=588, w=424)
    # --------------------------------------------------------------------------------------------------
    # n-ctl: /session-ctl
    add('<rect id="n-ctl" x="588" y="134" width="424" height="100" rx="5" class="blk"/>')
    add('<text x="606" y="162" class="node-title">/session-ctl</text>')
    add('<text x="606" y="186" class="node-sub">view rows, the viewer\'s heartbeat</text>')
    add('<text id="t-ctl-hb" x="606" y="214" class="status-mono">viewer heartbeat: 0.4 ms ago · alive</text>')

    # /session-v1 container
    add('<rect x="588" y="264" width="424" height="368" rx="5" class="blk"/>')
    add('<text x="606" y="292" class="node-title">/session-v1</text>')
    add(f'<text id="t-v1-hdr" x="994" y="292" class="status-mono" text-anchor="end">pub={init_state["published_slot"]} · claimed={init_state["claimed_slot"]}</text>')
    add('<text x="606" y="315" class="node-sub">header: published, claimed</text>')

    # Three ring slots + real 18x18 mini heatmaps + stats boxes
    for k in range(3):
        sy = SLOT_Y[k]
        seq_k = init_slot_seqs[k]
        snap_k = conv1_map[str(seq_k)]
        init_cls = "slot claimed" if k == int(init_state["claimed_slot"]) else "slot"
        init_lbl = "claimed" if k == int(init_state["claimed_slot"]) else "free"
        add(f'<rect id="s{k}" x="604" y="{sy}" width="292" height="{SLOT_H}" rx="4" class="{init_cls}"/>')
        add(f'<rect id="s{k}st" x="904" y="{sy}" width="92" height="{SLOT_H}" rx="4" class="{init_cls}"/>')
        add(f'<text x="618" y="{sy + 26}" class="slot-title">slot {k}</text>')
        add(f'<text id="s{k}seq" x="798" y="{sy + 26}" class="slot-seq" text-anchor="end">seq {seq_k}</text>')
        add(f'<text id="s{k}lbl" x="618" y="{sy + 49}" class="slot-lbl">{init_lbl}</text>')
        add(f'<text id="s{k}sub" x="618" y="{sy + 70}" class="slot-sub">step {snap_k["step"]}</text>')
        hm_sk_svg, hm_sw, hm_sh = heatmap_grid_svg(
            f"hm-s{k}", 814.0, float(sy + 6), cell=3.5, gap=0.35, tile_gap=1.0,
            colors=snap_k["colors"],
        )
        add(f'<rect x="{814.0 - 2:.1f}" y="{sy + 6 - 2:.1f}" width="{hm_sw + 4:.1f}" height="{hm_sh + 4:.1f}" rx="2" fill="{PLATE_FILL}" stroke="{RULE_FAINT}"/>')
        add(hm_sk_svg)
        add(f'<text x="950" y="{sy + 24}" class="stats-hdr" text-anchor="middle">stats</text>')
        add(f'<text id="s{k}min" x="950" y="{sy + 48}" class="stats-val" text-anchor="middle">{snap_k["vmin"]:+.2f}</text>')
        add(f'<text id="s{k}max" x="950" y="{sy + 68}" class="stats-val" text-anchor="middle">{snap_k["vmax"]:+.2f}</text>')

    # Four-state key & notes below /session-v1 (exact wording & swatches from old-streaming-figure.png)
    key_rows = (
        ("slot writing", "being written: the GPU copy is filling it"),
        ("slot published", "published: the newest snapshot, drawn next"),
        ("slot claimed", "claimed: the viewer is reading it for a frame"),
        ("slot", "free: the next copy can land here"),
    )
    for i, (cls, desc) in enumerate(key_rows):
        ky = 658 + i * 24
        add(f'<rect x="604" y="{ky - 11}" width="16" height="12" rx="2" class="{cls}"/>')
        add(f'<text x="630" y="{ky}" class="key-lbl">{esc(desc)}</text>')
    add('<text x="604" y="762" class="key-note">none free: the new snapshot is dropped, never waited for</text>')
    add('<text x="800" y="794" class="key-note" text-anchor="middle">one MTLBuffer per process over the same pages</text>')

    # --------------------------------------------------------------------------------------------------
    # Column 3: VIEWER PROCESS (nodes at x=1106, w=416)
    # --------------------------------------------------------------------------------------------------
    # n-shm: ShmSource
    add('<rect id="n-shm" x="1106" y="134" width="416" height="100" rx="5" class="blk"/>')
    add('<text x="1124" y="162" class="node-title">ShmSource</text>')
    add('<text x="1124" y="186" class="node-sub">heartbeat, newest completed slot</text>')
    add(
        f'<text id="t-shm-status" x="1124" y="214" class="status-mono">'
        f'{vfps:.1f} fps · holding slot {init_state["claimed_slot"]} (seq {init_viewer_seq})</text>'
    )

    # n-apply: caliper_core_live_apply
    add('<rect id="n-apply" x="1106" y="274" width="416" height="100" rx="5" class="blk hot"/>')
    add('<text x="1124" y="302" class="node-title">caliper_core_live_apply</text>')
    add('<text x="1124" y="326" class="node-sub">colormap pass reads the slot in place</text>')
    add(
        f'<text id="t-apply-status" x="1124" y="354" class="status-mono">'
        f'compute-imported · 0 copies · lat {prev_read_lat:.1f} ms</text>'
    )

    # Vertical intra-column arrows in Column 3 (x=1314)
    add('<path d="M 1314 234 L 1314 271" class="arrow" marker-end="url(#tip)"/>')
    add('<path d="M 1314 374 L 1314 403" class="arrow" marker-end="url(#tip)"/>')

    # n-frame: ImGui frame + 2x2 real mini-views
    add('<rect id="n-frame" x="1106" y="406" width="416" height="388" rx="5" class="blk frame"/>')
    add('<text x="1124" y="435" class="node-title">ImGui frame</text>')
    add(f'<text id="t-seq" x="1504" y="435" class="seq-readout" text-anchor="end">seq {init_viewer_seq}</text>')

    # Mini-view 1 (top-left): conv1.filters (real 18x18 mosaic)
    add('<text x="1124" y="463" class="mini-lbl">conv1.filters</text>')
    add('<rect x="1124" y="472" width="180" height="138" rx="3" class="spark"/>')
    hm_view_svg, hm_vw, hm_vh = heatmap_grid_svg(
        "hm-view", 1150.0, 477.0, cell=6.4, gap=0.5, tile_gap=1.4,
        colors=conv1_map[str(init_viewer_seq)]["colors"],
    )
    add(hm_view_svg)

    # Mini-view 2 (top-right): fc1.weight.hist (20 bronze bars)
    add('<text x="1324" y="463" class="mini-lbl">fc1.weight.hist</text>')
    add('<rect x="1324" y="472" width="180" height="138" rx="3" class="spark"/>')
    hist_bars = []
    init_bins = hist_snaps[0]["bins"]
    init_max_bin = max(init_bins) or 1
    for i, val in enumerate(init_bins):
        bh = max(1.5, 118.0 * val / init_max_bin) if val > 0 else 0.0
        bx = 1332.0 + i * 8.2
        by = 602.0 - bh
        hist_bars.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="6.6" height="{bh:.1f}" rx="0.8" class="bar"/>')
    add(f'<g id="hist">{"".join(hist_bars)}</g>')

    # Mini-view 3 (bottom-left): embedding (48 real 3D points)
    add('<text x="1124" y="633" class="mini-lbl">embedding</text>')
    add('<rect x="1124" y="642" width="180" height="138" rx="3" class="spark"/>')
    emb_dots = []
    for i, pt in enumerate(emb_snaps[0]["pts"]):
        col = EMB_PALETTE[pt[3] % len(EMB_PALETTE)]
        emb_dots.append(f'<circle cx="1214" cy="711" r="2.6" fill="{col}" class="pt"/>')
    add(f'<g id="emb">{"".join(emb_dots)}</g>')

    # Mini-view 4 (bottom-right): loss (real MNIST loss curve)
    add('<text x="1324" y="633" class="mini-lbl">loss</text>')
    add('<rect x="1324" y="642" width="180" height="138" rx="3" class="spark"/>')
    # Subtle horizontal grid references inside loss sparkline
    add('<line x1="1330" y1="770" x2="1498" y2="770" stroke="#232220" stroke-width="1"/>')
    y_loss_1 = 770.0 - 118.0 * (1.0 / loss_max)
    add(f'<line x1="1330" y1="{y_loss_1:.1f}" x2="1498" y2="{y_loss_1:.1f}" stroke="#232220" stroke-width="1" stroke-dasharray="3 3"/>')
    add('<polyline id="loss-line" class="loss" points=""/>')
    add(f'<circle id="loss-dot" cx="1332" cy="770" r="3" fill="{TEAL_ACTIVE}"/>')

    # --------------------------------------------------------------------------------------------------
    # Cross-Column Arrows & Moving Data Packets
    # --------------------------------------------------------------------------------------------------
    add('<path id="a-watched" d="M 588 184 L 498 184" class="arrow" marker-end="url(#tip)"/>')
    add('<text x="541" y="172" class="lbl" text-anchor="middle">watched?</text>')

    add('<path id="a-heartbeat" d="M 1106 184 L 1016 184" class="arrow" marker-end="url(#tip)"/>')
    add('<text x="1059" y="172" class="lbl" text-anchor="middle">heartbeat</text>')

    add(f'<path id="a-copy" d="M 494 460 L 600 {SLOT_MID_Y[1]}" class="arrow data" marker-end="url(#tip-data)"/>')
    add('<text id="lbl-copy" x="541" y="396" class="lbl" text-anchor="middle">GPU copy</text>')

    add(f'<path id="a-publish" d="M 494 621 L 600 {SLOT_MID_Y[1]}" class="arrow" marker-end="url(#tip)"/>')
    add('<text id="lbl-publish" x="541" y="638" class="lbl" text-anchor="middle">publish</text>')

    init_read_y = SLOT_MID_Y[int(init_state["claimed_slot"])]
    add(
        f'<path id="a-read" d="M 996 {init_read_y} C 1054 {init_read_y}, 1054 324, 1102 324" '
        'class="arrow data" marker-end="url(#tip-data)"/>'
    )
    add('<text id="lbl-read" x="1059" y="310" class="lbl" text-anchor="middle">read</text>')

    # Independent data packets so simultaneous GPU copy + viewer read animate concurrently.
    add('<g id="packet-copy" class="packet" opacity="0"><rect x="-11" y="-7" width="22" height="14" rx="2.5"/></g>')
    add('<g id="packet-read" class="packet" opacity="0"><rect x="-11" y="-7" width="22" height="14" rx="2.5"/></g>')

    # --------------------------------------------------------------------------------------------------
    # Bottom Footer inside Plate (y=828..864)
    # --------------------------------------------------------------------------------------------------
    add('<line x1="58" y1="826" x2="1542" y2="826" stroke="#242320" stroke-width="1"/>')
    footer_left = (
        f'Whole run ({counts["calls"]} steps, {run_calls_s:.2f} s): '
        f'{counts["rate_limited"]} rate-limited · {counts["published"]} published · '
        f'{counts["read"]} read ({vfps:.1f} fps) · {counts["unread"]} replaced unread · '
        f'{counts["dropped"]} dropped · {copies} copies'
    )
    add(f'<text x="58" y="855" class="footer-left">{esc(footer_left)}</text>')
    add(
        f'<text x="1542" y="855" class="footer-right" text-anchor="end">'
        f'recorded {esc(tr["recorded"])} · commit {esc(tr["commit"])}</text>'
    )

    # Embedded trace data for renderAt(t).
    data = {
        "spanMs": span_ms,
        "lead": LEAD_S,
        "sweep": sweep_s,
        "holdEnd": hold_end_s,
        "reset": RESET_S,
        "duration": duration_s,
        "slotMidY": list(SLOT_MID_Y),
        "scrubX": scrub_x,
        "scrubW": scrub_w,
        "vfps": round(vfps, 1),
        "embPalette": list(EMB_PALETTE),
        "initial": {
            "step": int(init_state["step"]),
            "loss": round(float(init_state["loss"]), 5),
            "publishedSlot": int(init_state["published_slot"]),
            "publishedSeq": int(init_state["published_seq"]),
            "claimedSlot": int(init_state["claimed_slot"]),
            "viewerSeq": init_viewer_seq,
            "slotSeqs": init_slot_seqs,
            "prevHbMs": prev_hb_ms,
            "prevReadLat": prev_read_lat,
        },
        "calls": calls_win,
        "watched": watched_win,
        "offers": offers_win,
        "publishes": pubs_win,
        "eventPolls": polls_win,
        "heartbeats": hbs_win,
        "reads": reads_win,
        "unreadRepls": unread_repls,
        "conv1": conv1_map,
        "hist": hist_snaps,
        "emb": emb_snaps,
        "loss": loss_values,
        "lossMax": loss_max,
    }

    page = f"""<!doctype html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width={W}, height={H}" />
    <title>Live Session · Snapshot Ring</title>
    <style>
      @font-face {{ font-family: "IBM Plex Sans Condensed"; src: url("assets/fonts/IBMPlexSansCondensed-Regular.ttf") format("truetype"); font-weight: 400; }}
      @font-face {{ font-family: "IBM Plex Mono"; src: url("assets/fonts/IBMPlexMono-Regular.woff2") format("woff2"); font-weight: 400; }}
      @font-face {{ font-family: "IBM Plex Mono"; src: url("assets/fonts/IBMPlexMono-Medium.woff2") format("woff2"); font-weight: 500; }}
      :root {{
        --ground: {OUTER_GROUND}; --plate: {PLATE_FILL}; --node: {NODE_FILL}; --node-on: {NODE_ACTIVE_FILL};
        --slot: {SLOT_FILL}; --rule: {RULE}; --rule-faint: {RULE_FAINT}; --parchment: {PARCHMENT};
        --secondary: {SECONDARY}; --faint: {FAINT}; --bronze: {BRONZE}; --bronze-on: {BRONZE_ACTIVE};
        --teal: {TEAL}; --teal-on: {TEAL_ACTIVE};
      }}
      * {{ margin: 0; padding: 0; box-sizing: border-box; }}
      html, body {{ width: {W}px; height: {H}px; overflow: hidden; background: var(--ground); }}
      #root {{ position: absolute; inset: 0; background: var(--ground); }}
      svg {{ position: absolute; inset: 0; font-family: "IBM Plex Sans Condensed", sans-serif; font-variant-numeric: tabular-nums; }}
      .kicker {{ font-size: 13px; letter-spacing: 0.19em; fill: var(--bronze-on); }}
      .subhead {{ font-size: 15px; fill: var(--secondary); }}
      .mono-md {{ font-family: "IBM Plex Mono", monospace; font-size: 14px; font-weight: 500; fill: var(--parchment); }}
      .badge-txt {{ font-size: 13px; fill: var(--secondary); }}
      .meta-right {{ font-size: 14px; fill: var(--secondary); }}
      .meta-right-dim {{ font-size: 13px; fill: var(--faint); }}
      .col-k {{ font-size: 13px; letter-spacing: 0.22em; fill: var(--faint); }}
      .col-sub {{ font-size: 14px; fill: var(--faint); }}
      .pkg {{ fill: none; stroke: var(--rule); stroke-width: 1; }}
      .blk {{ fill: var(--node); stroke: var(--rule); stroke-width: 1; }}
      .blk.hot {{ stroke: var(--bronze); stroke-width: 1.2; }}
      .blk.frame {{ stroke: var(--teal); stroke-width: 1.5; }}
      .blk.on {{ fill: var(--node-on); stroke: var(--bronze-on); stroke-width: 1.9; }}
      .blk.ctl-teal {{ fill: #1c2422; stroke: var(--teal-on); stroke-width: 1.8; }}
      .blk.frame.on {{ fill: #1c2422; stroke: var(--teal-on); stroke-width: 2.2; }}
      .node-title {{ font-family: "IBM Plex Mono", monospace; font-size: 17px; font-weight: 500; fill: var(--parchment); }}
      .node-sub {{ font-size: 15px; fill: var(--secondary); }}
      .status-pill {{ fill: #191815; stroke: #2c2b28; stroke-width: 1; }}
      .status-pill.skip {{ fill: #2a2722; stroke: #5a554c; stroke-width: 1; }}
      .status-pill.due {{ fill: #2f271d; stroke: var(--bronze-on); stroke-width: 1.1; }}
      .status-mono {{ font-family: "IBM Plex Mono", monospace; font-size: 12px; fill: var(--faint); }}
      .status-mono.hi {{ fill: var(--secondary); }}
      .status-mono.bronze {{ fill: var(--bronze-on); }}
      .status-mono.teal {{ fill: var(--teal-on); }}
      .status-mono.parch {{ fill: var(--parchment); }}
      .step-readout {{ font-family: "IBM Plex Mono", monospace; font-size: 16px; font-weight: 500; fill: var(--parchment); }}
      .win-count-hi {{ font-size: 14px; fill: var(--secondary); }}
      .win-count-lo {{ font-size: 13.5px; fill: var(--faint); }}
      .slot {{ fill: var(--slot); stroke: var(--rule); stroke-width: 1.1; }}
      .slot.writing {{ fill: rgba(179, 139, 89, 0.28); stroke: var(--bronze); stroke-width: 1.8; }}
      .slot.published {{ fill: #232220; stroke: var(--parchment); stroke-width: 1.8; }}
      .slot.claimed {{ fill: rgba(60, 169, 156, 0.16); stroke: var(--teal); stroke-width: 1.8; }}
      .slot-title {{ font-family: "IBM Plex Mono", monospace; font-size: 15px; font-weight: 500; fill: var(--parchment); }}
      .slot-seq {{ font-family: "IBM Plex Mono", monospace; font-size: 12.5px; fill: var(--secondary); }}
      .slot-lbl {{ font-size: 14.5px; fill: var(--parchment); }}
      .slot-lbl.claimed {{ fill: var(--teal-on); }}
      .slot-lbl.free {{ fill: var(--secondary); }}
      .slot-sub {{ font-family: "IBM Plex Mono", monospace; font-size: 11.5px; fill: var(--secondary); }}
      .slot-sub.unread {{ fill: var(--bronze-on); }}
      .stats-hdr {{ font-size: 13px; fill: var(--secondary); }}
      .stats-val {{ font-family: "IBM Plex Mono", monospace; font-size: 12px; fill: var(--secondary); }}
      .key-lbl {{ font-size: 14px; fill: var(--secondary); }}
      .key-note {{ font-size: 13.5px; fill: var(--faint); }}
      .seq-readout {{ font-family: "IBM Plex Mono", monospace; font-size: 15px; font-weight: 500; fill: var(--teal-on); }}
      .mini-lbl {{ font-size: 14px; fill: var(--secondary); }}
      .spark {{ fill: var(--plate); stroke: var(--rule-faint); stroke-width: 1; }}
      .bar {{ fill: var(--bronze); }}
      .pt {{ stroke: var(--plate); stroke-width: 0.75; }}
      .loss {{ fill: none; stroke: var(--teal); stroke-width: 1.7; stroke-linejoin: round; stroke-linecap: round; }}
      .arrow {{ fill: none; stroke: var(--faint); stroke-width: 1.3; }}
      .arrow.on {{ stroke: var(--parchment); stroke-width: 2.0; }}
      .arrow.teal-on {{ stroke: var(--teal-on); stroke-width: 2.0; }}
      .arrow.data {{ stroke: var(--bronze); stroke-width: 1.8; }}
      .arrow.data.on {{ stroke: var(--bronze-on); stroke-width: 2.8; }}
      .lbl {{ font-size: 13.5px; fill: var(--secondary); paint-order: stroke; stroke: var(--plate); stroke-width: 5px; stroke-linejoin: round; }}
      .packet rect {{ fill: var(--bronze-on); stroke: var(--plate); stroke-width: 1.8; }}
      .footer-left {{ font-size: 14.5px; fill: var(--secondary); }}
      .footer-right {{ font-family: "IBM Plex Mono", monospace; font-size: 12.5px; fill: var(--faint); }}
    </style>
  </head>
  <body>
    <div id="root" data-composition-id="main" data-no-timeline data-start="0" data-duration="{duration_s:.1f}" data-width="{W}" data-height="{H}">
      <svg id="figure" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
{chr(10).join("        " + line for line in svg)}
      </svg>
    </div>
    <script>
      const DATA = {json.dumps(data, separators=(",", ":"))};
      const el = (id) => document.getElementById(id);
      const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
      const easeInOut = (u) => (u < 0.5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2);

      const hmCells = {{
        train: [...el("hm-train").querySelectorAll("rect")],
        view: [...el("hm-view").querySelectorAll("rect")],
        slot: [0, 1, 2].map((k) => [...el("hm-s" + k).querySelectorAll("rect")]),
      }};
      const lastSeqPainted = {{ train: -1, view: -1, slot: [-1, -1, -1] }};
      const histBars = [...el("hist").querySelectorAll("rect")];
      const embDots = [...el("emb").querySelectorAll("circle")];
      let lastHistSeq = -1, lastEmbSeq = -1, lastLossStep = -1;

      const nodes = {{
        show: el("n-show"), ring: el("n-ring"), torch: el("n-torch"), event: el("n-event"),
        ctl: el("n-ctl"), shm: el("n-shm"), apply: el("n-apply"), frame: el("n-frame"),
      }};
      const arrows = {{
        watched: el("a-watched"), heartbeat: el("a-heartbeat"),
        copy: el("a-copy"), publish: el("a-publish"), read: el("a-read"),
      }};
      const packetCopy = el("packet-copy"), packetRead = el("packet-read");

      function paintHeatmap(targetKey, slotIdx, seq) {{
        const snap = DATA.conv1[String(seq)];
        if (!snap) return;
        const prev = slotIdx === null ? lastSeqPainted[targetKey] : lastSeqPainted.slot[slotIdx];
        if (prev === seq) return;
        if (slotIdx === null) lastSeqPainted[targetKey] = seq; else lastSeqPainted.slot[slotIdx] = seq;
        const cells = slotIdx === null ? hmCells[targetKey] : hmCells.slot[slotIdx];
        const cols = snap.colors;
        for (let i = 0; i < cells.length; i++) cells[i].setAttribute("fill", cols[i]);
      }}

      function paintHistogram(snap) {{
        if (!snap || snap.seq === lastHistSeq) return;
        lastHistSeq = snap.seq;
        const bins = snap.bins;
        let mx = 1;
        for (const v of bins) if (v > mx) mx = v;
        for (let i = 0; i < histBars.length; i++) {{
          const v = bins[i] || 0;
          const h = v > 0 ? Math.max(1.5, (118 * v) / mx) : 0;
          histBars[i].setAttribute("y", (602 - h).toFixed(1));
          histBars[i].setAttribute("height", h.toFixed(1));
        }}
      }}

      function paintEmbedding(snap, yaw) {{
        if (!snap) return;
        const pts = snap.pts, c = Math.cos(yaw), s = Math.sin(yaw);
        const colorChanged = snap.seq !== lastEmbSeq;
        if (colorChanged) lastEmbSeq = snap.seq;
        for (let i = 0; i < embDots.length && i < pts.length; i++) {{
          const [nx, ny, nz, cls] = pts[i];
          const xr = nx * c + nz * s, zr = -nx * s + nz * c;
          const dot = embDots[i];
          dot.setAttribute("cx", (1214 + xr * 68).toFixed(1));
          dot.setAttribute("cy", (711 - ny * 49 + zr * 11).toFixed(1));
          dot.setAttribute("r", clamp(2.6 + zr * 0.55, 1.9, 3.3).toFixed(2));
          if (colorChanged) dot.setAttribute("fill", DATA.embPalette[cls % DATA.embPalette.length]);
        }}
      }}

      function paintLoss(step) {{
        const n = clamp(step, 1, DATA.loss.length);
        if (n === lastLossStep) return;
        lastLossStep = n;
        const total = DATA.loss.length, maxV = DATA.lossMax, parts = [];
        let lastX = 1332, lastY = 770;
        for (let i = 0; i < n; i++) {{
          lastX = 1332 + (i / (total - 1)) * 164;
          lastY = 770 - clamp(DATA.loss[i] / maxV, 0, 1) * 118;
          parts.push(lastX.toFixed(1) + "," + lastY.toFixed(1));
        }}
        el("loss-line").setAttribute("points", parts.join(" "));
        el("loss-dot").setAttribute("cx", lastX.toFixed(1));
        el("loss-dot").setAttribute("cy", lastY.toFixed(1));
      }}

      function setArrowState(arrow, kind, on) {{
        if (kind === "data") {{
          arrow.setAttribute("class", on ? "arrow data on" : "arrow data");
          arrow.setAttribute("marker-end", on ? "url(#tip-data-on)" : "url(#tip-data)");
        }} else if (kind === "teal") {{
          arrow.setAttribute("class", on ? "arrow teal-on" : "arrow");
          arrow.setAttribute("marker-end", on ? "url(#tip-teal)" : "url(#tip)");
        }} else {{
          arrow.setAttribute("class", on ? "arrow on" : "arrow");
          arrow.setAttribute("marker-end", on ? "url(#tip-on)" : "url(#tip)");
        }}
      }}

      function placePacket(pkt, pathEl, frac, visible) {{
        if (!visible) {{ pkt.setAttribute("opacity", "0"); return; }}
        const pt = pathEl.getPointAtLength(clamp(frac, 0, 1) * pathEl.getTotalLength());
        pkt.setAttribute("transform", "translate(" + pt.x.toFixed(2) + " " + pt.y.toFixed(2) + ")");
        pkt.setAttribute("opacity", "1");
      }}

      function setStatus(id, text, tone) {{
        const node = el(id);
        node.textContent = text;
        node.setAttribute("class", tone ? "status-mono " + tone : "status-mono");
      }}

      function renderAt(tRaw) {{
        const t = clamp(tRaw, 0, DATA.duration);
        let scrubFrac = 0, ms = 0, inReset = false;
        if (t < DATA.lead) {{
          scrubFrac = 0; ms = 0;
        }} else if (t <= DATA.lead + DATA.sweep) {{
          scrubFrac = (t - DATA.lead) / DATA.sweep; ms = scrubFrac * DATA.spanMs;
        }} else if (t <= DATA.holdEnd) {{
          scrubFrac = 1; ms = DATA.spanMs;
        }} else {{
          inReset = true;
          const u = clamp((t - DATA.holdEnd) / DATA.reset, 0, 1);
          scrubFrac = 1 - easeInOut(u);
          ms = u < 0.5 ? DATA.spanMs : 0;
        }}

        const fillW = DATA.scrubW * scrubFrac;
        el("scrub-fill").setAttribute("width", fillW.toFixed(2));
        el("scrub-thumb").setAttribute("cx", (DATA.scrubX + fillW).toFixed(2));
        el("t-clock").textContent = ms.toFixed(2) + " ms / " + DATA.spanMs.toFixed(1) + " ms";

        // Derive exact real-trace state at replay time `ms`.
        let curStep = DATA.initial.step, curLoss = DATA.initial.loss;
        let winCalls = 0, winSkipped = 0, lastCall = null, skipCountAtLast = 0;
        for (const c of DATA.calls) {{
          if (c.t <= ms) {{
            winCalls++; if (!c.due) winSkipped++;
            curStep = c.step; curLoss = c.loss; lastCall = c; skipCountAtLast = winSkipped;
          }} else break;
        }}

        let activeOffer = null, lastOffer = null, latestTrainSeq = DATA.initial.viewerSeq;
        for (const o of DATA.offers) {{
          if (o.t <= ms) {{
            lastOffer = o;
            if (o.pubSeq !== null) latestTrainSeq = o.pubSeq;
            if (o.pubT !== null && ms < o.pubT) activeOffer = o;
          }} else break;
        }}

        let publishedSlot = DATA.initial.publishedSlot, publishedSeq = DATA.initial.publishedSeq;
        let winPublished = 0, lastPublish = null;
        const slotSeqs = DATA.initial.slotSeqs.slice();
        for (const p of DATA.publishes) {{
          if (p.t <= ms) {{
            winPublished++; publishedSlot = p.slot; publishedSeq = p.seq;
            slotSeqs[p.slot] = p.seq; lastPublish = p;
          }} else break;
        }}

        let claimedSlot = DATA.initial.claimedSlot, viewerSeq = DATA.initial.viewerSeq;
        let lastRead = null, lastReadLat = DATA.initial.prevReadLat, winRead = 0;
        for (const r of DATA.reads) {{
          if (r.t <= ms) {{
            winRead++; claimedSlot = r.slot; viewerSeq = r.seq; lastRead = r; lastReadLat = r.lat;
          }} else break;
        }}

        let winUnread = 0;
        const unreadSlotSeq = {{}};
        for (const u of DATA.unreadRepls) {{
          if (u.replacedT <= ms) {{
            winUnread++;
            if (slotSeqs[u.slot] === u.seq) unreadSlotSeq[u.slot] = u.seq;
          }}
        }}

        let lastHbMs = DATA.initial.prevHbMs, hbPulse = false;
        for (const h of DATA.heartbeats) {{
          if (h <= ms) {{ lastHbMs = h; if (!inReset && ms - h <= 1.4) hbPulse = true; }} else break;
        }}
        const hbAge = Math.max(0, ms - lastHbMs);

        let lastPoll = null, pollPulse = false;
        for (const ep of DATA.eventPolls) {{
          if (ep.t <= ms) {{ lastPoll = ep; if (!inReset && ms - ep.t <= 1.1) pollPulse = true; }} else break;
        }}

        const quiet = inReset || t > DATA.lead + DATA.sweep;
        const duePulse = !quiet && lastCall && lastCall.due && (ms - lastCall.t) <= 1.1;
        const skipPulse = !quiet && lastCall && !lastCall.due && (ms - lastCall.t) <= 1.4;
        const ringPulse = !quiet && lastOffer && (ms - lastOffer.t) >= 0.12 && (ms - lastOffer.t) <= 1.35;
        const copyActive = !quiet && activeOffer !== null;
        const publishPulse = !quiet && lastPublish && (ms - lastPublish.t) <= 1.5;
        const readPulse = !quiet && lastRead && (ms - lastRead.t) >= -0.05 && (ms - lastRead.t) <= 1.8;
        const framePulse = !quiet && lastRead && (ms - lastRead.t) >= 0.5 && (ms - lastRead.t) <= 2.5;
        const hbActive = !quiet && hbPulse;

        // Column 1: Training Process
        nodes.show.setAttribute("class", duePulse ? "blk on" : "blk");
        const showPill = el("show-pill");
        if (duePulse) {{
          showPill.setAttribute("class", "status-pill due");
          setStatus("t-show-status", "due (>= 16.7 ms) · watched? ok · step " + lastCall.step, "bronze");
        }} else if (skipPulse) {{
          showPill.setAttribute("class", "status-pill skip");
          setStatus("t-show-status", "rate-limited (< 16.7 ms) · skip #" + skipCountAtLast, "parch");
        }} else if (winCalls === 0) {{
          showPill.setAttribute("class", "status-pill");
          setStatus("t-show-status", "waiting for next training step", "");
        }} else {{
          showPill.setAttribute("class", "status-pill");
          setStatus("t-show-status", "step " + curStep + " · " + winSkipped + " rate-limited", "hi");
        }}

        nodes.ring.setAttribute("class", ringPulse ? "blk on" : "blk");
        setStatus("t-ring-status",
          lastOffer ? ("picked slot " + lastOffer.slot + " (step " + lastOffer.step + ") · 0 dropped") : "2 free slots · 0 dropped",
          ringPulse ? "bronze" : (lastOffer ? "hi" : ""));

        nodes.torch.setAttribute("class", copyActive ? "blk on" : "blk hot");
        if (copyActive) {{
          const copyMs = (activeOffer.pubT - activeOffer.t).toFixed(2);
          setStatus("t-torch-status", "slot " + activeOffer.slot + " · enq " + activeOffer.enqUs.toFixed(0) + " µs · " + copyMs + " ms", "bronze");
        }} else {{
          setStatus("t-torch-status", "conv1.filters · seq " + latestTrainSeq, "");
        }}
        paintHeatmap("train", null, latestTrainSeq);

        nodes.event.setAttribute("class", publishPulse ? "blk on" : "blk");
        if (publishPulse && lastPublish) {{
          setStatus("t-event-status", "slot " + lastPublish.slot + ": query() -> true · publish seq " + lastPublish.seq, "parch");
        }} else if (copyActive && activeOffer) {{
          const pollTag = (lastPoll && lastPoll.slot === activeOffer.slot && !lastPoll.done)
            ? ("slot " + activeOffer.slot + ": query() -> false (" + lastPoll.thread + ")")
            : ("slot " + activeOffer.slot + ": record() pending");
          setStatus("t-event-status", pollTag, pollPulse ? "bronze" : "hi");
        }} else {{
          setStatus("t-event-status", lastPublish ? ("last published: seq " + lastPublish.seq + " (slot " + lastPublish.slot + ")") : "idle · waiting for next offer", "");
        }}

        el("t-step").textContent = "step " + curStep + " · loss " + curLoss.toFixed(3);
        el("t-win-counts1").textContent = "window: " + winCalls + " calls · " + winSkipped + " rate-limited · " + winPublished + " published";
        el("t-win-counts2").textContent = winRead + " read · " + winUnread + " replaced unread · 0 dropped";

        // Column 2: Shared Memory
        if (duePulse) {{
          nodes.ctl.setAttribute("class", "blk on");
          setStatus("t-ctl-hb", "watched? ok · heartbeat " + hbAge.toFixed(1) + " ms ago", "bronze");
        }} else if (hbActive) {{
          nodes.ctl.setAttribute("class", "blk ctl-teal");
          setStatus("t-ctl-hb", "heartbeat write · 0.0 ms ago · alive", "teal");
        }} else {{
          nodes.ctl.setAttribute("class", "blk");
          setStatus("t-ctl-hb", "viewer heartbeat: " + hbAge.toFixed(1) + " ms ago · alive", "hi");
        }}

        el("t-v1-hdr").textContent = "pub=" + publishedSlot + " (seq " + publishedSeq + ") · claimed=" + claimedSlot;
        const writingSlot = activeOffer ? activeOffer.slot : -1;
        const hasPendingPublished = publishedSeq > viewerSeq;

        for (let k = 0; k < 3; k++) {{
          let state = "", label = "free", sub = "", subCls = "slot-sub";
          const snap = DATA.conv1[String(slotSeqs[k])];
          if (k === writingSlot) {{
            state = "writing"; label = "being written"; sub = "copying seq " + activeOffer.pubSeq;
          }} else if (k === claimedSlot) {{
            state = "claimed"; label = "claimed"; sub = "viewer frame · step " + snap.step;
          }} else if (hasPendingPublished && k === publishedSlot) {{
            state = "published"; label = "published"; sub = "newest · step " + snap.step;
          }} else if (unreadSlotSeq[k] !== undefined) {{
            label = "free"; sub = "replaced unread"; subCls = "slot-sub unread";
          }} else {{
            label = "free"; sub = "step " + snap.step;
          }}
          const cls = state ? "slot " + state : "slot";
          el("s" + k).setAttribute("class", cls);
          el("s" + k + "st").setAttribute("class", cls);
          el("s" + k + "seq").textContent = "seq " + slotSeqs[k];
          const lblNode = el("s" + k + "lbl");
          lblNode.textContent = label; lblNode.setAttribute("class", "slot-lbl " + (state || "free"));
          const subNode = el("s" + k + "sub");
          subNode.textContent = sub; subNode.setAttribute("class", subCls);
          paintHeatmap("slot", k, slotSeqs[k]);
          el("s" + k + "min").textContent = (snap.vmin >= 0 ? "+" : "") + snap.vmin.toFixed(2);
          el("s" + k + "max").textContent = (snap.vmax >= 0 ? "+" : "") + snap.vmax.toFixed(2);
        }}

        // Column 3: Viewer Process
        nodes.shm.setAttribute("class", hbActive ? "blk ctl-teal" : "blk");
        setStatus("t-shm-status",
          hbActive ? ("heartbeat -> /session-ctl · check pub=" + publishedSlot)
                   : (DATA.vfps.toFixed(1) + " fps · claimed slot " + claimedSlot + " (seq " + viewerSeq + ")"),
          hbActive ? "teal" : "hi");

        nodes.apply.setAttribute("class", readPulse ? "blk on" : "blk hot");
        setStatus("t-apply-status", "compute-imported · 0 copies · lat " + lastReadLat.toFixed(1) + " ms", readPulse ? "bronze" : "hi");
        nodes.frame.setAttribute("class", framePulse ? "blk frame on" : "blk frame");
        el("t-seq").textContent = "seq " + viewerSeq;

        paintHeatmap("view", null, viewerSeq);
        let curHist = DATA.hist[0];
        for (const hs of DATA.hist) {{ if (hs.readT <= ms) curHist = hs; else break; }}
        paintHistogram(curHist);
        let curEmb = DATA.emb[0];
        for (const es of DATA.emb) {{ if (es.readT <= ms) curEmb = es; else break; }}
        paintEmbedding(curEmb, 0.6 + 2 * Math.PI * (t / DATA.duration));
        paintLoss(curStep);

        // Cross-Column Arrows & Packets
        setArrowState(arrows.watched, "ctrl", duePulse);
        setArrowState(arrows.heartbeat, "teal", hbActive);

        const copyTargetSlot = activeOffer ? activeOffer.slot : (lastOffer ? lastOffer.slot : 1);
        arrows.copy.setAttribute("d", "M 494 460 L 600 " + DATA.slotMidY[copyTargetSlot]);
        setArrowState(arrows.copy, "data", copyActive);
        placePacket(packetCopy, arrows.copy, copyActive ? (ms - activeOffer.t) / Math.max(0.001, activeOffer.pubT - activeOffer.t) : 0, copyActive);

        const pubTargetSlot = lastPublish ? lastPublish.slot : copyTargetSlot;
        arrows.publish.setAttribute("d", "M 494 621 L 600 " + DATA.slotMidY[pubTargetSlot]);
        setArrowState(arrows.publish, "ctrl", publishPulse);

        const readSourceSlot = lastRead ? lastRead.slot : DATA.initial.claimedSlot;
        const readSourceY = DATA.slotMidY[readSourceSlot];
        arrows.read.setAttribute("d", "M 996 " + readSourceY + " C 1054 " + readSourceY + ", 1054 324, 1102 324");
        setArrowState(arrows.read, "data", readPulse);
        placePacket(packetRead, arrows.read, readPulse ? (ms - (lastRead.t - 0.05)) / 1.85 : 0, readPulse);
      }}

      window.addEventListener("hf-seek", (e) => renderAt(e.detail.time));
      renderAt(0);
    </script>
  </body>
</html>
"""

    out_path = HERE / "index.html"
    out_path.write_text(page)
    print(
        f"snapshot-ring: wrote {out_path.name} ({len(page) / 1024:.1f} KiB), "
        f"{duration_s:.1f} s ({LEAD_S}s lead + {sweep_s}s sweep + {HOLD_S}s hold + {RESET_S}s reset) "
        f"at 1/{SLOW}x speed, steps {win['step_start']}..{win['step_end']}, "
        f"window {win['counts']['calls']} calls / {win['counts']['rate_limited']} rate-limited / "
        f"{win['counts']['publishes']} published / {win['counts']['reads']} read / "
        f"{win['counts']['unread_replacements']} unread"
    )


if __name__ == "__main__":
    build_ring()
