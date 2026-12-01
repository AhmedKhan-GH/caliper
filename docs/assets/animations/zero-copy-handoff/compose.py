#!/usr/bin/env python3
"""Build the Zero-Copy Metal Frame-Trace HyperFrames composition from trace.json.

    .venv/bin/python docs/assets/animations/zero-copy-handoff/compose.py

Generates `docs/assets/animations/zero-copy-handoff/index.html` and copies the
bundled docs fonts into `docs/assets/animations/zero-copy-handoff/assets/fonts/`.
Every timestamp, byte count, span, arrow, and source-line citation comes directly
from `trace.json` and `scripts/site_frame_traces.resolve`.
"""
from __future__ import annotations

import html
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SCRIPTS_DIR = ROOT / "scripts"
FONTS_SRC = ROOT / "site" / "assets" / "fonts"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
from site_frame_traces import resolve  # noqa: E402

W, H, FPS = 1600, 900, 30
DURATION_S = 18.0
LEAD_S = 0.6
SWEEP_S = 14.4

# Two x34 magnified bands around Frame 47's microsecond CPU handoff and GPU execution.
BANDS: list[tuple[float, float, int]] = [
    (2.78, 2.94, 34),
    (3.22, 3.38, 34),
]

# Frame trace plot geometry inside Plate 2 (x=28, y=370, w=1544, h=516).
X0, X1 = 260.0, 1548.0
Y0, PITCH, TRACK = 456.0, 82.0, 22.0
Y_GRID_TOP = Y0 - 12.0   # 444.0
Y_BOTTOM = 860.0

FONTS = (
    "IBMPlexSansCondensed-Regular.ttf",
    "IBMPlexMono-Regular.woff2",
    "IBMPlexMono-Medium.woff2",
)

REC_PATH = "docs/assets/animations/zero-copy-handoff/record.py"
TORCH_PATH = "sdk/include/caliper/adapters/torch.hpp"
EMBED_VIEWS_PATH = "src/host/embed/embed_views.cpp"
METAL_RENDERER_PATH = "src/host/renderer/metal_renderer.mm"


def esc(s: object) -> str:
    return html.escape(str(s), quote=True)


def fmt_mib(num_bytes: int) -> str:
    return f"{num_bytes / (1024.0 * 1024.0):.2f} MiB"


def fmt_dur(ms: float) -> str:
    if ms < 0.0005:
        return "point event"
    if ms < 1.0:
        us = ms * 1000.0
        return f"{us:.1f} µs" if us < 100.0 else f"{us:.0f} µs"
    return f"{ms:.2f} ms"


def axis(bands: list[tuple[float, float, int]], total_ms: float):
    def units(t: float) -> float:
        return t + sum((k - 1) * max(0.0, min(t, b) - a) for a, b, k in bands)

    total_u = units(total_ms)

    def x_of(t: float) -> float:
        return round(X0 + (X1 - X0) * units(t) / total_u, 2)

    return x_of, units, total_u


def resolve_refs(commit_ref: str) -> dict[str, dict]:
    """Resolve all ref_keys using scripts/site_frame_traces.resolve."""
    specs: dict[str, tuple[str, tuple[str, ...]]] = {
        "train_forward": ("HEAD", (REC_PATH, "output = model(data)")),
        "train_backward": ("HEAD", (REC_PATH, "loss.backward()")),
        "train_step": ("HEAD", (REC_PATH, "opt.step()")),
        "train_wait_loss": ("HEAD", (REC_PATH, "loss_val = float(loss.item())")),
        "handoff_tensor": (commit_ref, (TORCH_PATH, "out.data = t.storage().mutable_data();")),
        "handoff_commit": (commit_ref, (TORCH_PATH, "torch::mps::commit();")),
        "view_import": (commit_ref, (EMBED_VIEWS_PATH, "alloc = bridge->import_allocation(src.data, window,")),
        "view_order": (commit_ref, (METAL_RENDERER_PATH, "[sig encodeSignalEvent:ev value:v];")),
        "view_encode": (
            commit_ref,
            (
                METAL_RENDERER_PATH,
                "[enc dispatchThreadgroups:groups threadsPerThreadgroup:tg];",
                "bool colormap_compute_from(",
            ),
        ),
        "frame_new_frame": (commit_ref, (METAL_RENDERER_PATH, "canvas_drawable_ = [canvas_layer_ nextDrawable];")),
        "frame_view_ui": (commit_ref, (EMBED_VIEWS_PATH, "ImGui::Image((ImTextureID)v.tex, sz);")),
        "frame_render": (
            commit_ref,
            (
                METAL_RENDERER_PATH,
                "ImGui_ImplMetal_RenderDrawData(ImGui::GetDrawData(),",
                "void canvas_render() override {",
            ),
        ),
        "gpu_signal": (commit_ref, (METAL_RENDERER_PATH, "[sig encodeSignalEvent:ev value:v];")),
        "gpu_wait_event": (commit_ref, (METAL_RENDERER_PATH, "[cb encodeWaitForEvent:ev value:v];")),
        "gpu_cmap": (commit_ref, (METAL_RENDERER_PATH, "kernel void cmap_f32(device const float*  src  [[buffer(0)]],")),
        "gpu_imgui_draw": (
            commit_ref,
            (
                METAL_RENDERER_PATH,
                "ImGui_ImplMetal_RenderDrawData(ImGui::GetDrawData(),",
                "void canvas_render() override {",
            ),
        ),
        "display_present": (commit_ref, (METAL_RENDERER_PATH, "[canvas_cmd_ presentDrawable:canvas_drawable_];")),
    }

    prev_cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        resolved: dict[str, dict] = {}
        for key, (ref, spec) in specs.items():
            resolved[key] = resolve(ref, ref, spec)
        return resolved
    finally:
        os.chdir(prev_cwd)


def build_plate1_svg(tr: dict) -> list[str]:
    """Plate 1 (x=28, y=14, w=1544, h=346): Apple Silicon package, DRAM pages, totals strip."""
    out: list[str] = []
    machine = tr["machine"]
    tensor = tr["tensor"]
    totals = tr["totals"]
    counts = tr["counts"]
    display = tr["display"]

    chip_name = machine["chip"]
    tensor_mib = fmt_mib(totals["tensor_bytes"])
    texture_mib = fmt_mib(totals["texture_bytes"])
    drawable_mib = fmt_mib(totals["drawable_bytes"])
    reads_mib = fmt_mib(totals["gpu_reads_bytes"])
    writes_mib = fmt_mib(totals["gpu_writes_bytes"])
    shape = tensor["shape"]
    dtype_short = "f32" if tensor["dtype"] == "float32" else tensor["dtype"]

    # Outer Plate 1 card
    out.append('<rect x="28" y="14" width="1544" height="346" rx="8" class="plate"/>')

    # --- Left: Apple Silicon Package (x=46..956, y=24..298) ---
    out.append('<rect x="46" y="24" width="910" height="274" rx="10" class="pkg"/>')
    out.append('<text x="64" y="42" class="k">APPLE SILICON PACKAGE</text>')
    out.append(f'<text x="938" y="42" class="k" text-anchor="end">{esc(chip_name.upper())}</text>')

    # Inner SoC Die (x=64..628, y=52..286)
    out.append('<rect x="64" y="52" width="564" height="234" rx="4" class="die"/>')
    out.append('<text x="80" y="69" class="k">SOC</text>')

    # CPU block (x=80, y=76, w=236, h=74)
    out.append('<g id="hw-cpu">')
    out.append('<rect x="80" y="76" width="236" height="74" rx="3" class="blk"/>')
    out.append('<text x="94" y="92" class="t">CPU</text>')
    for r in range(3):
        cy = 98 + r * 12
        row = "".join(
            f'<rect x="{94 + c * 35}" y="{cy}" width="26" height="9" rx="1.5" class="core cpu-core"/>'
            for c in range(6)
        )
        out.append(row)
    out.append('<text x="94" y="144" class="n">encodes command buffers</text>')
    out.append('</g>')

    # Neural Engine block (x=80, y=156, w=236, h=28) - dimmed without dropping text contrast
    out.append('<rect x="80" y="156" width="236" height="28" rx="3" class="blk-recessed"/>')
    out.append('<text x="94" y="174" class="t dim-t">NEURAL ENGINE</text>')

    # Display Engine block (x=80, y=190, w=236, h=40) - teal stroke
    out.append('<g id="hw-display">')
    out.append('<rect x="80" y="190" width="236" height="40" rx="3" class="blk hot-frame"/>')
    out.append('<text x="94" y="206" class="t">DISPLAY ENGINE</text>')
    out.append('<text x="94" y="222" class="n">scans the frame out</text>')
    out.append('</g>')

    # GPU block (x=330, y=76, w=282, h=154) - bronze stroke + 7x7 cores
    out.append('<g id="hw-gpu">')
    out.append('<rect x="330" y="76" width="282" height="154" rx="3" class="blk hot"/>')
    out.append('<text x="344" y="92" class="t">GPU</text>')
    for r in range(7):
        gy = 98 + r * 15.5
        row = "".join(
            f'<rect x="{344 + c * 37}" y="{gy:.1f}" width="29" height="11.5" rx="1.5" class="core on gpu-core"/>'
            for c in range(7)
        )
        out.append(row)
    out.append('<text x="344" y="222" class="n">torch&#x27;s kernels, Caliper&#x27;s pass</text>')
    out.append('</g>')

    # Shared bottom bars inside SoC
    out.append('<rect x="80" y="236" width="532" height="20" rx="3" class="blk"/>')
    out.append('<text x="346" y="250" class="t" text-anchor="middle">SYSTEM LEVEL CACHE</text>')
    out.append('<rect x="80" y="260" width="532" height="20" rx="3" class="blk-recessed"/>')
    out.append('<text x="346" y="274" class="t dim-t" text-anchor="middle">MEMORY CONTROLLERS</text>')

    # Two LPDDR 4-die stacks (x=672..938, y=52..164 and y=174..286)
    for y_mem in (52, 174):
        dies = "".join(
            f'<rect x="690" y="{y_mem + 25 + k * 21}" width="230" height="15" rx="2" class="memdie"/>'
            for k in range(4)
        )
        out.append(
            f'<rect x="672" y="{y_mem}" width="266" height="112" rx="4" class="mem"/>'
            f'<text x="805" y="{y_mem + 18}" class="t" text-anchor="middle">LPDDR</text>{dies}'
        )

    # Two 5-line horizontal memory buses between SoC (628) and LPDDR (672)
    for y_bus in (96, 218):
        out.append(
            "".join(
                f'<line x1="628" y1="{y_bus + i * 6}" x2="672" y2="{y_bus + i * 6}" class="bus"/>'
                for i in range(5)
            )
        )

    # --- Right: DRAM PAGES zoom (x=988..1554, y=24..298) ---
    out.append('<text x="990" y="42" class="k">DRAM PAGES</text>')
    out.append('<path d="M 938 174 L 988 52 M 938 286 L 988 296" class="zoom"/>')
    out.append('<rect x="988" y="50" width="566" height="248" rx="4" class="zoomframe"/>')

    # 8 x 20 page grid (160 cells)
    grid_x, grid_y = 1002.0, 62.0
    cols, rows = 8, 20
    pw, ph, px_pitch, py_pitch = 17.0, 9.0, 20.0, 11.2

    regions = [
        (
            8,
            32,
            "tensor",
            "pg-tensor",
            "TENSOR",
            [
                f"{tensor['name']} MTLBuffer, {tensor_mib}",
                "written by torch's kernels",
                "read by Caliper's pass",
            ],
            78.0,
        ),
        (
            48,
            32,
            "texture",
            "pg-texture",
            "TEXTURE",
            [
                f"MTLTexture, {texture_mib}",
                "written by Caliper's pass",
                "sampled by ImGui's draw",
            ],
            136.0,
        ),
        (
            96,
            16,
            "frame",
            "pg-frame",
            "FRAME",
            [
                f"CAMetalDrawable, {drawable_mib}",
                "written by ImGui's draw",
                "read by the display engine",
            ],
            194.0,
        ),
        (
            136,
            3,
            "commands",
            "pg-commands",
            "COMMANDS",
            [
                "written by the CPU",
            ],
            258.0,
        ),
    ]

    owner: dict[int, tuple[str, str]] = {}
    for first, count, cls, gid, *_ in regions:
        for idx in range(first, first + count):
            owner[idx] = (cls, gid)

    # Render neutral background pages grouped by row, then grouped active regions so JS can emphasize them
    for r in range(rows):
        row_cells = []
        y_cell = grid_y + r * py_pitch
        for c in range(cols):
            idx = r * cols + c
            if idx in owner:
                continue
            x_cell = grid_x + c * px_pitch
            row_cells.append(
                f'<rect x="{x_cell:.1f}" y="{y_cell:.1f}" width="{pw:.1f}" height="{ph:.1f}" rx="1.5" class="page"/>'
            )
        if row_cells:
            out.append("".join(row_cells))

    bx = grid_x + cols * px_pitch + 6.0  # 1168.0
    note_x = bx + 28.0                   # 1196.0
    for first, count, cls, gid, title, lines, ty in regions:
        cells_html = []
        for idx in range(first, first + count):
            r, c = divmod(idx, cols)
            x_cell = grid_x + c * px_pitch
            y_cell = grid_y + r * py_pitch
            cells_html.append(
                f'<rect x="{x_cell:.1f}" y="{y_cell:.1f}" width="{pw:.1f}" height="{ph:.1f}" '
                f'rx="1.5" class="page {cls}"/>'
            )
        out.append(f'<g id="{gid}">{"".join(cells_html)}</g>')

        top = grid_y + (first // cols) * py_pitch
        bottom = grid_y + ((first + count - 1) // cols) * py_pitch + ph
        mid = (top + bottom) / 2.0
        note_lines = "".join(
            f'<text x="{note_x:.1f}" y="{ty + 14.0 + j * 13.0:.1f}" class="n">{esc(line_txt)}</text>'
            for j, line_txt in enumerate(lines)
        )
        out.append(
            f'<path d="M {bx:.1f} {top + 1.5:.1f} L {bx + 6:.1f} {top + 1.5:.1f} '
            f'L {bx + 6:.1f} {bottom - 1.5:.1f} L {bx:.1f} {bottom - 1.5:.1f}" class="bracket"/>'
            f'<line x1="{bx + 6:.1f}" y1="{mid:.1f}" x2="{note_x - 8:.1f}" y2="{mid:.1f}" class="leader"/>'
            f'<text x="{note_x:.1f}" y="{ty:.1f}" class="t">{esc(title)}</text>{note_lines}'
        )

    # --- Totals Strip (x=46..1554, y=306..352) ---
    out.append('<line x1="46" y1="306" x2="1554" y2="306" class="rulefaint"/>')
    stats_items = [
        ("EXAMPLE", f"{tensor['name']} · {shape[0]} × {shape[1]} {dtype_short}", "plain", ""),
        ("GPU READS", reads_mib, "tensor", f"({totals['gpu_reads_bytes']:,} B)"),
        ("GPU WRITES", writes_mib, "texture-warm", f"({totals['gpu_writes_bytes']:,} B)"),
        ("COPIES", str(totals["copies_total"]), "plain", f"({counts['recorded_frames']} frames)"),
        ("CPU TOUCHES", f"{totals['cpu_touches_bytes']} bytes", "plain", ""),
    ]
    col_w = (1554.0 - 46.0) / len(stats_items)
    for i, (label, value, vcls, sub) in enumerate(stats_items):
        sx = 46.0 + i * col_w
        if i > 0:
            out.append(f'<line x1="{sx:.1f}" y1="313" x2="{sx:.1f}" y2="351" class="rulefaint"/>')
        tx = sx + (16.0 if i > 0 else 0.0)
        out.append(f'<text x="{tx:.1f}" y="324" class="k">{esc(label)}</text>')
        if sub:
            out.append(
                f'<text x="{tx:.1f}" y="346" class="v {vcls}">{esc(value)}'
                f'<tspan class="v-sub" dx="8">{esc(sub)}</tspan></text>'
            )
        else:
            out.append(f'<text x="{tx:.1f}" y="346" class="v {vcls}">{esc(value)}</text>')

    _ = display
    return out


def build_plate2_svg(tr: dict, resolved: dict[str, dict]):
    """Plate 2 (x=28, y=370, w=1544, h=516): Control bar + 5-lane Metal frame trace."""
    out: list[str] = []
    win = tr["window"]
    machine = tr["machine"]
    totals = tr["totals"]
    display = tr["display"]

    total_ms = float(win["duration_ms"])
    x_of, units_of, total_u = axis(BANDS, total_ms)
    slow_outer = round(1000.0 / (total_u / SWEEP_S))
    presented_measured = bool(win.get("presented_time_measured", False))
    display_asleep = bool(display.get("display_asleep", False))
    nominal_refresh_ms = float(display.get("nominal_refresh_ms", 1000.0 / 60.0))

    # Outer Plate 2 card
    out.append('<rect x="28" y="370" width="1544" height="516" rx="8" class="plate"/>')

    # --- Control / Header Bar (y=380..412) ---
    hz = int(round(display.get("screen_max_fps", 60)))
    out.append(f'<text x="48" y="400" class="k">FRAME TRACE · {hz} HZ</text>')

    # Play/pause button chrome (showing pause icon as in running trace)
    out.append('<rect x="216" y="382" width="28" height="26" rx="4" class="tb-btn"/>')
    out.append('<rect x="225.5" y="389.5" width="3" height="11" rx="0.5" class="tb-icon"/>')
    out.append('<rect x="231.5" y="389.5" width="3" height="11" rx="0.5" class="tb-icon"/>')

    # Progress scrubber track + dynamic bronze fill + thumb (x=260..700, w=440)
    scrubber_x, scrubber_w, scrubber_y = 260.0, 440.0, 393.0
    out.append(f'<rect x="{scrubber_x:.0f}" y="{scrubber_y:.0f}" width="{scrubber_w:.0f}" height="4" rx="2" class="scrub-track"/>')
    out.append(f'<rect id="scrub-fill" x="{scrubber_x:.0f}" y="{scrubber_y:.0f}" width="0" height="4" rx="2" class="scrub-fill"/>')
    out.append(f'<circle id="scrub-thumb" cx="{scrubber_x:.0f}" cy="{scrubber_y + 2:.0f}" r="6" class="scrub-thumb"/>')

    # Tabular millisecond readout
    out.append('<text id="clock" x="716" y="400" class="clock">0.00 ms</text>')

    # Speed pill badge
    out.append('<rect x="794" y="383" width="244" height="24" rx="4" class="speed-pill"/>')
    out.append(
        f'<text x="916" y="399" class="speed-txt" text-anchor="middle">'
        f'1/{slow_outer}× speed · ×34 in handoff bands</text>'
    )

    # Right-aligned provenance note
    note_txt = (
        f"Measured on {machine['chip']} · PyTorch {machine['torch']} · "
        f"{totals['copies_total']} copies"
    )
    out.append(f'<text x="1548" y="400" class="tb-note" text-anchor="end">{esc(note_txt)}</text>')

    # --- Time Axis, Magnified Bands, Grid Lines, Ticks, Unmeasured VSYNC ---
    band_edges = [x_of(e) for a, b, _ in BANDS for e in (a, b)]
    for a, b, k in BANDS:
        xa, xb = x_of(a), x_of(b)
        out.append(
            f'<rect x="{xa:.2f}" y="{Y_GRID_TOP:.1f}" width="{xb - xa:.2f}" '
            f'height="{Y_BOTTOM - Y_GRID_TOP:.1f}" class="band"/>'
        )
        out.append(f'<text x="{xa + 5:.2f}" y="{Y0 - 30:.1f}" class="band-l">×{k}</text>')

    outer_ticks = [
        float(ms)
        for ms in range(0, int(total_ms) + 1, 2)
        if not any(a <= ms <= b for a, b, _ in BANDS)
        and all(abs(x_of(float(ms)) - e) > 28.0 for e in band_edges)
    ]
    inner_ticks = [2.80, 2.85, 2.90, 3.25, 3.30, 3.35]
    all_ticks = sorted(set(outer_ticks + inner_ticks))

    tick_labels_svg: list[str] = []
    for ms in all_ticks:
        tx = x_of(ms)
        out.append(f'<line x1="{tx:.2f}" y1="{Y_GRID_TOP:.1f}" x2="{tx:.2f}" y2="{Y_BOTTOM:.1f}" class="grid"/>')
        if ms == total_ms:
            label = f"{ms:g} ms"
            anchor = "end"
            tx_lbl = tx - 6.0
        elif ms in inner_ticks:
            label = f"{ms:.2f}"
            anchor = "middle"
            tx_lbl = tx
        else:
            label = f"{ms:g}"
            anchor = "middle"
            tx_lbl = tx
        tick_labels_svg.append(
            f'<text x="{tx_lbl:.2f}" y="{Y0 - 17:.1f}" class="tick" text-anchor="{anchor}">{label}</text>'
        )

    # Schematic unmeasured VSYNC marker (drawn WITHOUT a numeric timestamp when display was asleep)
    vsync_x = x_of(nominal_refresh_ms)
    out.append(f'<line x1="{X0:.2f}" y1="{Y0 - 38:.1f}" x2="{X0:.2f}" y2="{Y_BOTTOM:.1f}" class="vsync-dim"/>')
    out.append(f'<line x1="{vsync_x:.2f}" y1="{Y0 - 38:.1f}" x2="{vsync_x:.2f}" y2="{Y_BOTTOM:.1f}" class="vsync"/>')
    if presented_measured and win.get("vsync_ms") is not None:
        out.append(f'<text x="{vsync_x + 6:.2f}" y="{Y0 - 30:.1f}" class="vsync-l">VSYNC</text>')
    else:
        out.append(
            f'<text x="{vsync_x - 6:.2f}" y="{Y0 - 30:.1f}" class="vsync-l" text-anchor="end">'
            f'VSYNC (unmeasured · display asleep)</text>'
        )

    # --- Five Lane Headers and Track Backgrounds ---
    lane_defs = [
        ("TRAINING THREAD", "CPU · Python, torch on MPS"),
        ("FRAME THREAD", "CPU · Caliper Embed host"),
        ("TORCH'S QUEUE", "GPU · MTLCommandQueue"),
        ("CALIPER'S QUEUE", "GPU · MTLCommandQueue"),
        ("DISPLAY", "scan-out (display asleep)" if display_asleep else "scan-out"),
    ]
    for i, (lname, lsub) in enumerate(lane_defs):
        ly = Y0 + i * PITCH
        out.append(f'<text x="48" y="{ly + 9:.1f}" class="lane-name">{esc(lname)}</text>')
        out.append(f'<text x="48" y="{ly + 25:.1f}" class="lane-sub">{esc(lsub)}</text>')
        out.append(f'<rect x="{X0:.1f}" y="{ly:.1f}" width="{X1 - X0:.1f}" height="{TRACK:.1f}" rx="3" class="track"/>')

    # --- Causal Arrows (rendered behind lane text readouts, over track bars) ---
    arrow_times: list[float] = []
    for j, arr in enumerate(win["arrows"]):
        la, ta = int(arr["from_lane"]), float(arr["from_ms"])
        lb, tb = int(arr["to_lane"]), float(arr["to_ms"])
        ya = Y0 + la * PITCH + (TRACK - 2.0 if lb > la else 2.0)
        yb = Y0 + lb * PITCH + (2.0 if lb > la else TRACK - 2.0)
        xa, xb = x_of(ta), x_of(tb)
        arrow_times.append(ta)
        out.append(
            f'<g id="flow-{j}" class="flow">'
            f'<path d="M {xa:.2f} {ya:.1f} L {xb:.2f} {yb:.1f}" marker-end="url(#arrow-metal)"/>'
            f'</g>'
        )

    # Unmeasured dashed present arrow from ImGui draw end -> schematic VSYNC on Lane 4
    present_info = win.get("present_arrow_unmeasured")
    present_idx = len(arrow_times)
    if present_info and not presented_measured:
        p_from_ms = float(present_info["from_ms"])
        pa_x = x_of(p_from_ms)
        pa_y = Y0 + 3 * PITCH + (TRACK - 2.0)
        pb_x = vsync_x
        pb_y = Y0 + 4 * PITCH + 2.0
        mx, my = (pa_x + pb_x) / 2.0, (pa_y + pb_y) / 2.0
        arrow_times.append(p_from_ms)
        out.append(
            f'<g id="flow-{present_idx}" class="flow flow-unmeasured">'
            f'<path d="M {pa_x:.2f} {pa_y:.1f} L {pb_x:.2f} {pb_y:.1f}" '
            f'class="present-path" marker-end="url(#arrow-teal)"/>'
            f'<text x="{mx + 8:.1f}" y="{my - 4:.1f}" class="al-unmeasured" text-anchor="middle">'
            f'present (unmeasured)</text>'
            f'</g>'
        )

    # --- Segments on All Five Lanes ---
    js_segs: list[dict] = []
    for idx, s in enumerate(win["segs"]):
        lane = int(s["lane"])
        a = float(s["start_ms"])
        b = float(s["end_ms"])
        kind = str(s["kind"])
        subkind = str(s.get("subkind", ""))
        short = str(s.get("short", ""))
        ref_key = str(s.get("ref_key", ""))
        ly = Y0 + lane * PITCH
        xa, xb = x_of(a), x_of(b)
        raw_w = xb - xa

        # Honest visual widths: crisp bronze marker for zero-duration GPU signals, subtle ticks for tiny MPS transfers/events
        is_point_signal = (subkind == "signal")
        is_minor_gpu = (lane == 2 and subkind in ("transfer", "event"))
        if is_point_signal:
            w = max(raw_w, 4.5)
            rx_draw = min(xa, X1 - w)
        elif is_minor_gpu:
            w = max(raw_w, 1.5)
            rx_draw = min(xa, X1 - w)
        elif lane == 1 and a > 18.0:
            # Frame 48 sits outside the x34 bands; keep exact widths >= 1.2 px so it does not overflow X1
            w = max(raw_w, 1.2)
            rx_draw = min(xa, X1 - w)
        else:
            w = max(raw_w, 2.6)
            rx_draw = min(xa, X1 - w)

        seg_cls = f"seg k-{kind}"
        if is_minor_gpu:
            seg_cls += " k-minor"
        if is_point_signal:
            seg_cls += " k-signal"

        fill_attr = ' fill="url(#wait-metal)"' if kind == "wait" else ""
        parts = [
            f'<g id="seg-{idx}" class="{seg_cls}">',
            f'<rect x="{rx_draw:.2f}" y="{ly + 2.5:.1f}" width="{w:.2f}" height="{TRACK - 5.0:.1f}" rx="2.5"{fill_attr}/>',
        ]
        # Only draw short label inside span when comfortably wider than condensed text
        if short and w >= len(short) * 5.2 + 10.0:
            parts.append(
                f'<text x="{rx_draw + 6.0:.2f}" y="{ly + 15.0:.1f}" class="seglab">{esc(short)}</text>'
            )
        parts.append('</g>')
        out.append("".join(parts))

        # Prepare live readout strings (zero invented numbers for unmeasured display_prev!)
        r = resolved.get(ref_key)
        if ref_key == "display_prev" and not presented_measured:
            lbl = "display asleep during capture — scan-out unmeasured"
            where = ""
            code = "MTLDrawable.presentedTime unavailable while host display sleeps"
        else:
            dur_ms = b - a
            dur_str = fmt_dur(dur_ms)
            base_lbl = str(s["label"])
            if ref_key == "gpu_torch" and s.get("in_mps_commit"):
                base_lbl = "torch's MPS kernels committed before handoff"
            lbl = f"{base_lbl} ({dur_str})"
            where = f"{r['f']}:{r['ln']}" if r else ""
            code = r["code"] if r else ""

        js_segs.append(
            {
                "i": idx,
                "l": lane,
                "a": a,
                "b": b,
                "k": kind,
                "sub": subkind,
                "rk": ref_key,
                "lbl": lbl,
                "where": where,
                "code": code,
            }
        )

    # --- Live Two-Line Readout Under Each Lane Track ---
    for i in range(5):
        ly = Y0 + i * PITCH
        out.append(
            f'<text x="{X0:.1f}" y="{ly + 38:.1f}" class="now-l">'
            f'<tspan id="lane-lbl-{i}" class="lbl idle">idle</tspan>'
            f'<tspan id="lane-where-{i}" class="where" dx="12"></tspan>'
            f'</text>'
        )
        out.append(f'<text id="lane-code-{i}" x="{X0:.1f}" y="{ly + 55:.1f}" class="now-c"></text>')

    # --- Moving Playhead (rendered below tick labels so tick digits remain crisp under playhead) ---
    out.append(
        f'<g id="playhead" class="playhead" transform="translate({X0:.2f} 0)">'
        f'<line x1="0" y1="{Y0 - 30:.1f}" x2="0" y2="{Y_BOTTOM:.1f}"/>'
        f'<path d="M -5 {Y0 - 34:.1f} L 5 {Y0 - 34:.1f} L 0 {Y0 - 27:.1f} Z"/>'
        f'</g>'
    )
    out.append("".join(tick_labels_svg))

    js_data = {
        "T": total_ms,
        "U": round(total_u, 6),
        "X0": X0,
        "X1": X1,
        "lead": LEAD_S,
        "sweep": SWEEP_S,
        "scrubberX": scrubber_x,
        "scrubberW": scrubber_w,
        "bands": [list(b) for b in BANDS],
        "segs": js_segs,
        "arrows": arrow_times,
    }
    return out, js_data


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width={W}, height={H}" />
    <title>Zero-Copy Metal Frame Trace</title>
    <style>
      @font-face {{
        font-family: "IBM Plex Sans Condensed";
        src: url("assets/fonts/IBMPlexSansCondensed-Regular.ttf") format("truetype");
        font-weight: 400;
        font-style: normal;
      }}
      @font-face {{
        font-family: "IBM Plex Mono";
        src: url("assets/fonts/IBMPlexMono-Regular.woff2") format("woff2");
        font-weight: 400;
        font-style: normal;
      }}
      @font-face {{
        font-family: "IBM Plex Mono";
        src: url("assets/fonts/IBMPlexMono-Medium.woff2") format("woff2");
        font-weight: 500;
        font-style: normal;
      }}
      :root {{
        --deep: #12110f;
        --ground: #181715;
        --plate: #201f1c;
        --plate-hover: #2a2925;
        --rule: #4b4945;
        --rule-faint: #2c2b28;
        --parchment: #e8e0d0;
        --secondary: #c1baaa;
        --faint: #8f897c;
        --bronze: #b38b59;
        --bronze-hi: #d2ab78;
        --teal: #3ca99c;
        --teal-hi: #5cc7b9;
      }}
      * {{ margin: 0; padding: 0; box-sizing: border-box; }}
      html, body {{ width: {W}px; height: {H}px; overflow: hidden; background: var(--ground); }}
      #root {{ position: absolute; inset: 0; background: var(--ground); }}
      svg {{
        position: absolute;
        inset: 0;
        font-family: "IBM Plex Sans Condensed", sans-serif;
        font-variant-numeric: tabular-nums;
      }}

      /* Plate containers */
      .plate {{ fill: var(--deep); stroke: var(--rule-faint); stroke-width: 1; }}
      .rulefaint {{ stroke: var(--rule-faint); stroke-width: 1; }}

      /* Plate 1: Apple Silicon package & DRAM pages */
      .pkg {{ fill: none; stroke: var(--rule); stroke-width: 1; }}
      .die {{ fill: #1c1b18; stroke: var(--rule); stroke-width: 1; }}
      .blk {{ fill: var(--plate); stroke: var(--rule); stroke-width: 1; }}
      .blk-recessed {{ fill: #171614; stroke: #33312d; stroke-width: 1; }}
      .blk.hot {{ stroke: var(--bronze); stroke-width: 1.2; }}
      .blk.hot-frame {{ stroke: var(--teal); stroke-width: 1.2; }}
      .hw-active .blk {{ stroke: var(--bronze-hi); fill: #262420; }}
      .hw-active .blk.hot {{ stroke: var(--bronze-hi); fill: #262420; stroke-width: 1.6; }}
      .core {{ fill: #2e2d29; }}
      .hw-active .cpu-core {{ fill: rgba(232, 224, 208, 0.24); }}
      .core.on {{ fill: rgba(179, 139, 89, 0.42); }}
      .hw-active .gpu-core {{ fill: rgba(210, 171, 120, 0.58); }}
      .mem {{ fill: #1f1e1b; stroke: var(--rule); stroke-width: 1; }}
      .memdie {{ fill: var(--plate-hover); }}
      .bus {{ stroke: var(--rule); stroke-width: 1; }}
      .zoom {{ fill: none; stroke: var(--rule); stroke-dasharray: 2 4; stroke-width: 1; }}
      .zoomframe {{ fill: #151412; stroke: var(--rule); stroke-width: 1; }}
      .page {{ fill: var(--plate-hover); }}
      .page.tensor {{ fill: var(--bronze); }}
      .page.texture {{ fill: rgba(179, 139, 89, 0.50); }}
      .page.frame {{ fill: var(--teal); }}
      .page.commands {{ fill: var(--parchment); }}
      .pg-pulse .page.tensor {{ fill: var(--bronze-hi); }}
      .pg-pulse .page.texture {{ fill: rgba(210, 171, 120, 0.78); }}
      .pg-pulse .page.frame {{ fill: var(--teal-hi); }}
      .pg-pulse .page.commands {{ fill: #f5efe2; }}
      .bracket {{ fill: none; stroke: var(--faint); stroke-width: 1; }}
      .leader {{ stroke: var(--rule); stroke-width: 1; }}

      /* Typography */
      .k {{ font-size: 11px; letter-spacing: 0.20em; fill: var(--faint); }}
      .t {{ font-size: 12px; letter-spacing: 0.14em; fill: var(--parchment); }}
      .t.dim-t {{ fill: var(--faint); }}
      .n {{ font-size: 12px; fill: var(--secondary); }}
      .v {{ font-size: 18px; fill: var(--parchment); }}
      .v.tensor {{ fill: #c9a273; }}
      .v.texture-warm {{ fill: #d6cbb5; }}
      .v-sub {{ font-size: 12.5px; fill: var(--faint); font-family: "IBM Plex Mono", monospace; }}

      /* Plate 2: Control bar */
      .tb-btn {{ fill: var(--plate); stroke: var(--rule); stroke-width: 1; }}
      .tb-icon {{ fill: var(--parchment); }}
      .scrub-track {{ fill: var(--plate-hover); }}
      .scrub-fill {{ fill: var(--bronze); }}
      .scrub-thumb {{ fill: var(--bronze-hi); stroke: var(--deep); stroke-width: 1.5; }}
      .clock {{ font-family: "IBM Plex Mono", monospace; font-size: 13.5px; font-weight: 500; fill: var(--parchment); }}
      .speed-pill {{ fill: var(--plate); stroke: var(--rule-faint); stroke-width: 1; }}
      .speed-txt {{ font-family: "IBM Plex Mono", monospace; font-size: 11px; fill: var(--secondary); }}
      .tb-note {{ font-size: 12.5px; fill: var(--faint); }}

      /* Plate 2: Frame trace grid, bands, lanes */
      .grid {{ stroke: var(--rule-faint); stroke-width: 1; }}
      .tick {{
        font-family: "IBM Plex Mono", monospace;
        font-size: 11px;
        fill: var(--faint);
        paint-order: stroke;
        stroke: var(--deep);
        stroke-width: 4px;
        stroke-linejoin: round;
      }}
      .band {{ fill: rgba(232, 224, 208, 0.035); stroke: var(--rule); stroke-dasharray: 2 3; stroke-width: 1; }}
      .band-l {{ font-family: "IBM Plex Mono", monospace; font-size: 11px; fill: var(--faint); }}
      .vsync-dim {{ stroke: rgba(60, 169, 156, 0.45); stroke-dasharray: 3 4; stroke-width: 1; }}
      .vsync {{ stroke: var(--teal); stroke-dasharray: 3 4; stroke-width: 1; }}
      .vsync-l {{ font-size: 10.5px; letter-spacing: 0.14em; fill: var(--teal); }}
      .lane-name {{ font-size: 11.5px; letter-spacing: 0.16em; fill: var(--parchment); }}
      .lane-sub {{ font-size: 12.5px; fill: var(--faint); }}
      .track {{ fill: #1a1916; }}

      /* Spans */
      .k-torch rect {{ fill: #34322d; }}
      .k-torch.k-minor rect {{ fill: #292723; }}
      .k-torch.on rect {{ fill: #5a564c; }}
      .k-caliper rect {{ fill: rgba(179, 139, 89, 0.28); stroke: rgba(179, 139, 89, 0.78); stroke-width: 1; }}
      .k-caliper.k-signal rect {{ fill: rgba(179, 139, 89, 0.72); stroke: var(--bronze-hi); stroke-width: 1; }}
      .k-caliper.on rect {{ fill: var(--bronze); stroke: var(--bronze-hi); stroke-width: 1.2; }}
      .k-wait rect {{ stroke: var(--rule); stroke-width: 1; }}
      .k-wait.on rect {{ stroke: var(--parchment); stroke-width: 1.2; }}
      .hatch {{ stroke: var(--rule); stroke-width: 2; }}
      .k-screen rect {{ fill: rgba(60, 169, 156, 0.13); stroke: rgba(60, 169, 156, 0.48); stroke-width: 1; }}
      .k-screen.on rect {{ fill: rgba(60, 169, 156, 0.22); stroke: var(--teal); stroke-width: 1; }}
      .seglab {{ font-size: 12px; fill: var(--secondary); }}
      .k-wait .seglab {{ paint-order: stroke; stroke: #1a1916; stroke-width: 4px; stroke-linejoin: round; }}
      .on .seglab {{ fill: var(--parchment); }}
      .k-caliper.on .seglab {{ fill: var(--deep); }}

      /* Causal arrows */
      .flow path {{ fill: none; stroke: var(--parchment); stroke-width: 1.25; opacity: 0.24; }}
      .flow.fired path {{ opacity: 1; }}
      .flow-unmeasured .present-path {{ stroke: var(--teal); stroke-dasharray: 4 4; opacity: 0.30; }}
      .flow-unmeasured.fired .present-path {{ opacity: 0.92; }}
      .tip {{ fill: var(--parchment); }}
      .tip-teal {{ fill: var(--teal); }}
      .al-unmeasured {{
        font-size: 11.5px;
        fill: var(--faint);
        paint-order: stroke;
        stroke: var(--deep);
        stroke-width: 4px;
        stroke-linejoin: round;
      }}
      .flow-unmeasured.fired .al-unmeasured {{ fill: var(--teal-hi); }}

      /* Live lane readouts */
      .now-l, .now-c {{
        paint-order: stroke;
        stroke: var(--deep);
        stroke-width: 6px;
        stroke-linejoin: round;
      }}
      .now-l .lbl {{ font-size: 13px; fill: var(--parchment); }}
      .now-l .lbl.idle {{ fill: var(--faint); }}
      .now-l .where {{ font-family: "IBM Plex Mono", monospace; font-size: 11.5px; fill: var(--faint); }}
      .now-c {{ font-family: "IBM Plex Mono", monospace; font-size: 11.5px; fill: var(--secondary); }}

      /* Playhead */
      .playhead line {{ stroke: var(--bronze); stroke-width: 1.5; }}
      .playhead path {{ fill: var(--bronze); }}
    </style>
  </head>
  <body>
    <div id="root" data-composition-id="main" data-no-timeline data-start="0" data-duration="{duration}" data-width="{W}" data-height="{H}">
      <svg id="figure" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
        <defs>
          <pattern id="wait-metal" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <line x1="0" y1="0" x2="0" y2="6" class="hatch"/>
          </pattern>
          <marker id="arrow-metal" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M0,1 L10,5 L0,9 Z" class="tip"/>
          </marker>
          <marker id="arrow-teal" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M0,1 L10,5 L0,9 Z" class="tip-teal"/>
          </marker>
        </defs>
        <rect x="0" y="0" width="{W}" height="{H}" fill="#181715"/>
{svg}
      </svg>
    </div>
    <script>
      const DATA = {data};
      const el = (id) => document.getElementById(id);
      const clamp = (x, a, b) => Math.min(b, Math.max(a, x));

      const uOf = (t) =>
        t + DATA.bands.reduce((v, [a, b, k]) => v + (k - 1) * Math.max(0, Math.min(t, b) - a), 0);

      const ts = [0, ...DATA.bands.flatMap(([a, b]) => [a, b]), DATA.T];
      const us = ts.map(uOf);
      const U = us[us.length - 1];

      const tOf = (v) => {{
        let i = 0;
        while (i < us.length - 2 && v > us[i + 1]) i++;
        return ts[i] + ((v - us[i]) * (ts[i + 1] - ts[i])) / (us[i + 1] - us[i]);
      }};

      const xOf = (ms) => DATA.X0 + ((DATA.X1 - DATA.X0) * uOf(ms)) / U;

      const segEls = DATA.segs.map((s) => el("seg-" + s.i));
      const flowEls = DATA.arrows.map((_, j) => el("flow-" + j));
      const playhead = el("playhead");
      const clock = el("clock");
      const scrubFill = el("scrub-fill");
      const scrubThumb = el("scrub-thumb");
      const hwCpu = el("hw-cpu");
      const hwGpu = el("hw-gpu");
      const pgTensor = el("pg-tensor");
      const pgTexture = el("pg-texture");
      const pgFrame = el("pg-frame");
      const pgCommands = el("pg-commands");
      const laneReadouts = [0, 1, 2, 3, 4].map((i) => ({{
        lbl: el("lane-lbl-" + i),
        where: el("lane-where-" + i),
        code: el("lane-code-" + i),
      }}));

      function renderAt(videoSec) {{
        const prog = clamp((videoSec - DATA.lead) / DATA.sweep, 0, 1);
        const v = prog * U;
        const ms = tOf(v);
        const px = xOf(ms);

        playhead.setAttribute("transform", `translate(${{px.toFixed(2)}} 0)`);
        clock.textContent = ms.toFixed(2) + " ms";
        const sw = DATA.scrubberW * prog;
        scrubFill.setAttribute("width", sw.toFixed(2));
        scrubThumb.setAttribute("cx", (DATA.scrubberX + sw).toFixed(2));

        const activeIdx = [-1, -1, -1, -1, -1];
        for (let idx = 0; idx < DATA.segs.length; idx++) {{
          const s = DATA.segs[idx];
          let on = false;
          if (s.sub === "signal") {{
            // Instantaneous hardware signal (GPUStartTime == GPUEndTime): light over its 5 us marker window
            on = s.a <= ms && ms <= s.a + 0.005;
          }} else if (s.l === 4 && ms >= DATA.T) {{
            on = true;
          }} else {{
            on = s.a <= ms && ms < s.b;
          }}
          segEls[idx].classList.toggle("on", on);
          if (on) activeIdx[s.l] = idx;
        }}

        for (let j = 0; j < DATA.arrows.length; j++) {{
          flowEls[j].classList.toggle("fired", ms >= DATA.arrows[j]);
        }}

        for (let l = 0; l < 5; l++) {{
          const idx = activeIdx[l];
          const s = idx >= 0 ? DATA.segs[idx] : null;
          const r = laneReadouts[l];
          r.lbl.textContent = s ? s.lbl : "idle";
          r.lbl.classList.toggle("idle", !s);
          r.where.textContent = s ? s.where : "";
          r.code.textContent = s ? s.code : "";
        }}

        // Subtle synchronized Plate 1 hardware & DRAM page emphasis
        const s0 = activeIdx[0] >= 0 ? DATA.segs[activeIdx[0]] : null;
        const s1 = activeIdx[1] >= 0 ? DATA.segs[activeIdx[1]] : null;
        const s2 = activeIdx[2] >= 0 ? DATA.segs[activeIdx[2]] : null;
        const s3 = activeIdx[3] >= 0 ? DATA.segs[activeIdx[3]] : null;

        const cpuActive = Boolean((s0 && s0.k === "torch") || s1);
        const gpuActive = Boolean((s2 && s2.sub === "kernels") || (s3 && s3.k === "caliper"));
        hwCpu.classList.toggle("hw-active", cpuActive);
        hwGpu.classList.toggle("hw-active", gpuActive);

        const tensorHot = Boolean((s2 && s2.sub === "kernels") || (s3 && s3.rk === "gpu_cmap"));
        const textureHot = Boolean(s3 && (s3.rk === "gpu_cmap" || s3.rk === "gpu_imgui_draw"));
        const frameHot = Boolean(s3 && s3.rk === "gpu_imgui_draw");
        const cmdHot = Boolean(s1);
        pgTensor.classList.toggle("pg-pulse", tensorHot);
        pgTexture.classList.toggle("pg-pulse", textureHot);
        pgFrame.classList.toggle("pg-pulse", frameHot);
        pgCommands.classList.toggle("pg-pulse", cmdHot);
      }}

      window.addEventListener("hf-seek", (e) => renderAt(e.detail.time));
      renderAt(0);
    </script>
  </body>
</html>
"""


def build_zero_copy() -> None:
    trace_path = HERE / "trace.json"
    tr = json.loads(trace_path.read_text(encoding="utf-8"))
    resolved = resolve_refs(tr["commit"])

    fonts_dst = HERE / "assets" / "fonts"
    fonts_dst.mkdir(parents=True, exist_ok=True)
    for fname in FONTS:
        shutil.copyfile(FONTS_SRC / fname, fonts_dst / fname)

    svg_lines: list[str] = []
    svg_lines.extend(build_plate1_svg(tr))
    plate2_lines, js_data = build_plate2_svg(tr, resolved)
    svg_lines.extend(plate2_lines)

    page = HTML_TEMPLATE.format(
        W=W,
        H=H,
        duration=DURATION_S,
        svg="\n".join("        " + line for line in svg_lines),
        data=json.dumps(js_data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"),
    )
    out_path = HERE / "index.html"
    out_path.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    build_zero_copy()
