"""Record the live-streaming snapshot ring trace while the canonical MNIST example trains.

    PYTHONPATH=<build>/py python docs/assets/animations/snapshot-ring/record.py \
        --data-dir <MNIST cache> --steps 900 --out docs/assets/animations/snapshot-ring/trace.json

The script runs `caliper.examples.mnist.main(["--mode", "attach", ...])` without changes. Before the example asks
for its session, the script opens that session and attaches a headless `caliper-viewer` with `--stats` and
`--latency-log`, so the example finds a viewer and opens no window. The session files go to a private work folder
(`CALIPER_DATA_DIR`), never to Caliper's own data folder.

The script follows the `conv1.filters` view and captures every event and real tensor payload needed for the
three-column streaming figure, timestamped on macOS `CLOCK_UPTIME_RAW` (`time.monotonic_ns()`):

- `calls`: every `caliper.show` of `conv1.filters`, with step, rate-limit outcome, slot state, and step loss.
- `watched`: timestamp of the `/session-ctl` attachment check (`tr.attached()`) for each `conv1.filters` call.
- `offers`: every rate-limit pass with slot pick, GPU copy enqueue start/end around `plan.write(slot)`, and stamp.
- `publishes`: every completed snapshot published to `/session-v1` with slot, seq, stamp, and step.
- `reads`: every `conv1.filters` snapshot applied by `caliper-viewer`, matched from `--latency-log`.
- `heartbeats`: `/session-ctl` `viewer_heartbeat_ns` writes recovered from `tr._client.viewer()` at 0.5 ms polling.
- `claim_transitions`: every change in `(published_slot, reading_slot, prev_slot)` observed on `/session-v1`.
- `step_losses`: exact float32 training NLL loss for all steps, read from the shared `loss` series buffer at flush.
- `window`: a selected 80-96 ms replay window (preferring 85 ms) after step 250 with real mini-view payloads
  (`conv1.filters` 18x18 mosaic, `fc1.weight.hist` 64-bin and 20-bin counts, `embedding` 48-point 3D scatter with
  digit labels, `loss_series`, and `event_polls` from `SnapshotRing._poll_view`).
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import platform
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

VIEW = "conv1.filters"
HIST_VIEW = "fc1.weight.hist"
EMB_VIEW = "embedding"
LOSS_VIEW = "loss"
EMB_SAMPLE_COUNT = 48
HIST_AGG_BINS = 20


def machine(torch) -> dict:
    def sysctl(name: str) -> str:
        return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True).stdout.strip()

    return {
        "chip": sysctl("machdep.cpu.brand_string"),
        "macos": platform.mac_ver()[0],
        "python": platform.python_version(),
        "torch": torch.__version__,
    }


def git_commit() -> str:
    root = Path(__file__).resolve().parents[4]
    out = subprocess.run(["git", "-C", str(root), "rev-parse", "--short=9", "HEAD"], capture_output=True, text=True)
    return out.stdout.strip()


def stats_line(line: str) -> dict:
    """The key=value pairs of one `[caliper-viewer] stats` line."""
    out = {}
    for part in line.split():
        if "=" in part:
            k, v = part.split("=", 1)
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


def rebin_histogram(counts: list[float], target_bins: int = HIST_AGG_BINS) -> list[int]:
    """Rebin a uniform histogram into `target_bins` equal-width bins with mass-conserving overlap."""
    n = len(counts)
    out = [0.0] * target_bins
    step = n / target_bins
    for j in range(target_bins):
        a = j * step
        b = (j + 1) * step
        i0 = int(math.floor(a))
        i1 = min(n, int(math.ceil(b)))
        acc = 0.0
        for i in range(i0, i1):
            ov = min(i + 1.0, b) - max(float(i), a)
            if ov > 0.0:
                acc += float(counts[i]) * ov
        out[j] = acc
    return [int(round(v)) for v in out]


def stride_indices(total: int, count: int) -> list[int]:
    """Deterministic floor-stride indices matching `caliper._dataview._stride`."""
    return [(i * total) // count for i in range(count)]


def quantize_flat(arr, decimals: int = 4) -> list[float | None]:
    """Flatten a float array to JSON-safe floats rounded to `decimals`, mapping NaN/inf to None."""
    out: list[float | None] = []
    for x in arr.reshape(-1).tolist():
        if math.isfinite(x):
            out.append(round(float(x), decimals))
        else:
            out.append(None)
    return out


def match_latency_log(lat_entries: list[tuple[int, float]], publishes: list[dict]) -> list[dict]:
    """Match `--latency-log` apply records against one view's publishes by stamp within 100 ns."""
    if not publishes:
        return []
    stamps = sorted(p["stamp"] for p in publishes)
    by_stamp = {p["stamp"]: p for p in publishes}
    reads: list[dict] = []
    for t, lat_ms in lat_entries:
        stamp = t - round(lat_ms * 1e6)
        i = bisect.bisect_left(stamps, stamp)
        near = min(
            (stamps[j] for j in (i - 1, i) if 0 <= j < len(stamps)),
            key=lambda s: abs(s - stamp),
            default=None,
        )
        if near is not None and abs(near - stamp) <= 100:
            hit = by_stamp[near]
            reads.append({"t": t, "seq": hit["seq"], "slot": hit["slot"], "latency_ms": lat_ms})
    return reads


def select_window(
    calls: list[dict],
    offers: list[dict],
    publishes: list[dict],
    reads: list[dict],
    heartbeats: list[int],
    hist_snaps: list[dict],
    emb_snaps: list[dict],
    after_step: int = 250,
) -> tuple[int, int, float]:
    """Choose a rich 80-96 ms replay window (preferring 85.0 ms) after `after_step`."""
    read_seqs = {r["seq"] for r in reads}
    pub_by_stamp = {p["stamp"]: p for p in publishes}
    unread_pairs = [(p, nxt) for p, nxt in zip(publishes, publishes[1:]) if p["seq"] not in read_seqs]
    step_cutoff = next((c["t"] for c in calls if c["step"] >= after_step), None)
    if step_cutoff is None:
        raise RuntimeError(f"no calls at or after step {after_step}")
    max_step = calls[-1]["step"] - 10 if len(calls) > 20 else calls[-1]["step"]

    candidates_t: list[tuple[int, int]] = []
    for c in calls:
        if c["step"] >= after_step and c["due"]:
            candidates_t.append((c["t"] - 2_000_000, 1))
    for r in reads:
        if r["t"] >= step_cutoff:
            candidates_t.append((r["t"] - 2_000_000, 0))

    for span_ms in (85.0, 90.0, 96.0, 80.0):
        span_ns = round(span_ms * 1e6)
        best: tuple[tuple, int, int] | None = None
        for a, is_due_anchor in candidates_t:
            b = a + span_ns
            w_calls = [c for c in calls if a <= c["t"] < b]
            if not w_calls or w_calls[0]["step"] < after_step or w_calls[-1]["step"] > max_step:
                continue
            w_limited = sum(1 for c in w_calls if not c["due"])
            if w_limited < 12:
                continue
            w_taken = [o for o in offers if a <= o["t"] < b and o.get("taken")]
            if len(w_taken) < 4:
                continue
            w_pubs = [p for p in publishes if a <= p["t"] < b]
            if len(w_pubs) < 4 or {p["slot"] for p in w_pubs} != {0, 1, 2}:
                continue
            w_reads = [r for r in reads if a <= r["t"] < b]
            if len(w_reads) < 3:
                continue
            w_hbs = [h for h in heartbeats if a <= h < b]
            if len(w_hbs) < 3:
                continue
            w_unread = [(p, nxt) for p, nxt in unread_pairs if a < p["t"] and nxt["t"] < b]
            if len(w_unread) < 1:
                continue

            # Score for clean visual structure: learned phase (steps 350-650), clean start, rich updates.
            step0 = w_calls[0]["step"]
            in_sweet_spot = 1 if 350 <= step0 <= 650 else 0
            pending_at_a = sum(
                1
                for o in offers
                if o.get("taken")
                and o.get("stamp") is not None
                and o["stamp"] <= a
                and (o["stamp"] not in pub_by_stamp or pub_by_stamp[o["stamp"]]["t"] > a)
            )
            w_emb = sum(1 for e in emb_snaps if a < e["pub_t"] <= b)
            w_hist = sum(1 for h in hist_snaps if a < h["pub_t"] <= b)
            ideal_unread = 1 if 1 <= len(w_unread) <= 2 else 0
            score = (
                in_sweet_spot,
                1 if pending_at_a == 0 else 0,
                is_due_anchor,
                ideal_unread,
                1 if w_emb >= 2 else 0,
                min(len(w_pubs), 6),
                min(w_hist, 6),
                -abs(step0 - 460),
            )
            if best is None or score > best[0]:
                best = (score, a, b)
        if best is not None:
            return best[1], best[2], span_ms

    raise RuntimeError("no 80-96 ms window satisfied all replay selection requirements")


def build_window_payload(
    win_a: int,
    win_b: int,
    span_ms: float,
    calls: list[dict],
    watched_records: list[dict],
    offers: list[dict],
    publishes: list[dict],
    reads: list[dict],
    heartbeats: list[int],
    claim_transitions: list[dict],
    event_polls: list[dict],
    step_losses: list[float],
    conv1_snaps: list[dict],
    hist_snaps: list[dict],
    emb_snaps: list[dict],
    conv1_read_by_seq: dict[int, int],
    hist_read_by_seq: dict[int, int],
    emb_read_by_seq: dict[int, int],
) -> dict:
    """Assemble the compact replay window and real mini-view payloads for `[win_a, win_b]`."""
    read_seqs = {r["seq"] for r in reads}
    pub_by_stamp = {p["stamp"]: p for p in publishes}

    w_calls = [c for c in calls if win_a <= c["t"] < win_b]
    w_watched = [w for w in watched_records if win_a <= w["t"] < win_b]
    w_offers = [o for o in offers if win_a <= o["t"] < win_b]
    w_pubs = [p for p in publishes if win_a <= p["t"] < win_b]
    w_reads = [r for r in reads if win_a <= r["t"] < win_b]
    w_hbs = [h for h in heartbeats if win_a <= h < win_b]
    w_claims = [ct for ct in claim_transitions if win_a <= ct["t"] < win_b]
    w_polls = [ep for ep in event_polls if win_a <= ep["t"] <= win_b]
    w_unread = [
        {
            "seq": p["seq"],
            "slot": p["slot"],
            "pub_t": p["t"],
            "replaced_t": nxt["t"],
            "replaced_by_seq": nxt["seq"],
        }
        for p, nxt in zip(publishes, publishes[1:])
        if p["seq"] not in read_seqs and win_a < p["t"] and nxt["t"] < win_b
    ]

    # Exact initial state at win_a.
    calls_before = [c for c in calls if c["t"] <= win_a]
    init_step = calls_before[-1]["step"] if calls_before else 0
    init_loss = step_losses[init_step - 1] if 1 <= init_step <= len(step_losses) else None
    pubs_before = [p for p in publishes if p["t"] <= win_a]
    last_pub = pubs_before[-1] if pubs_before else None
    reads_before = [r for r in reads if r["t"] <= win_a]
    last_read = reads_before[-1] if reads_before else None

    slot_seqs: list[int | None] = [None, None, None]
    for p in pubs_before:
        slot_seqs[p["slot"]] = p["seq"]

    pending_slots = []
    for o in offers:
        if o.get("taken") and o.get("stamp") is not None and o["stamp"] <= win_a:
            pub = pub_by_stamp.get(o["stamp"])
            if pub is None or pub["t"] > win_a:
                pending_slots.append({"slot": o["slot"], "stamp": o["stamp"], "step": o["step"]})

    # conv1.filters snapshots: initial contents of slots 0..2 + last read + all published/taken in window.
    needed_conv1_seqs: set[int] = {s for s in slot_seqs if s is not None}
    if last_read is not None:
        needed_conv1_seqs.add(last_read["seq"])
    for p in w_pubs:
        needed_conv1_seqs.add(p["seq"])
    for o in w_offers:
        if o.get("taken") and o.get("stamp") in pub_by_stamp:
            needed_conv1_seqs.add(pub_by_stamp[o["stamp"]]["seq"])

    conv1_out = []
    conv1_shape = [18, 18]
    for snap in conv1_snaps:
        if snap["seq"] in needed_conv1_seqs:
            conv1_shape = snap["shape"]
            conv1_out.append({
                "seq": snap["seq"],
                "slot": snap["slot"],
                "step": snap["step"],
                "stamp": snap["stamp"],
                "pub_t": snap["pub_t"],
                "read_t": conv1_read_by_seq.get(snap["seq"]),
                "vmin": round(snap["vmin"], 4),
                "vmax": round(snap["vmax"], 4),
                "values": quantize_flat(snap["payload"], 4),
            })

    # fc1.weight.hist snapshots: last read <= win_a, last published <= win_a, plus all published in (win_a, win_b].
    hist_before = [h for h in hist_snaps if h["pub_t"] <= win_a]
    hist_read_before = [h for h in hist_before if hist_read_by_seq.get(h["seq"]) is not None and hist_read_by_seq[h["seq"]] <= win_a]
    hist_in = [h for h in hist_snaps if win_a < h["pub_t"] <= win_b]
    needed_hist_seqs: set[int] = {h["seq"] for h in hist_in}
    if hist_before:
        needed_hist_seqs.add(hist_before[-1]["seq"])
    if hist_read_before:
        needed_hist_seqs.add(hist_read_before[-1]["seq"])
    hist_out = []
    for snap in hist_snaps:
        if snap["seq"] not in needed_hist_seqs:
            continue
        bins64 = [int(round(float(x))) for x in snap["payload"].reshape(-1).tolist()]
        hist_out.append({
            "seq": snap["seq"],
            "slot": snap["slot"],
            "step": snap["step"],
            "stamp": snap["stamp"],
            "pub_t": snap["pub_t"],
            "read_t": hist_read_by_seq.get(snap["seq"]),
            "vmin": round(snap["vmin"], 4),
            "vmax": round(snap["vmax"], 4),
            "bins20": rebin_histogram(bins64, HIST_AGG_BINS),
            "bins64": bins64,
        })

    # embedding snapshots: last read <= win_a, last published <= win_a, plus all published in (win_a, win_b].
    emb_before = [e for e in emb_snaps if e["pub_t"] <= win_a]
    emb_read_before = [e for e in emb_before if emb_read_by_seq.get(e["seq"]) is not None and emb_read_by_seq[e["seq"]] <= win_a]
    emb_in = [e for e in emb_snaps if win_a < e["pub_t"] <= win_b]
    needed_emb_seqs: set[int] = {e["seq"] for e in emb_in}
    if emb_before:
        needed_emb_seqs.add(emb_before[-1]["seq"])
    if emb_read_before:
        needed_emb_seqs.add(emb_read_before[-1]["seq"])
    emb_selected = [e for e in emb_snaps if e["seq"] in needed_emb_seqs]
    total_pts = int(emb_selected[0]["payload"].shape[0]) if emb_selected else 512
    sample_idx = stride_indices(total_pts, min(EMB_SAMPLE_COUNT, total_pts))
    emb_out = []
    for snap in emb_selected:
        pts = snap["payload"]
        aux = snap["aux"]
        st = snap["stats"]
        sampled = [
            [
                round(float(pts[i, 0]), 4),
                round(float(pts[i, 1]), 4),
                round(float(pts[i, 2]), 4),
                int(round(float(aux[i]))),
            ]
            for i in sample_idx
        ]
        bbox = [round(float(st[k]), 4) for k in range(2, 8)]
        emb_out.append({
            "seq": snap["seq"],
            "slot": snap["slot"],
            "step": snap["step"],
            "stamp": snap["stamp"],
            "pub_t": snap["pub_t"],
            "read_t": emb_read_by_seq.get(snap["seq"]),
            "bbox": bbox,
            "points": sampled,
        })

    step_start = w_calls[0]["step"]
    step_end = w_calls[-1]["step"]

    return {
        "t_start": win_a,
        "t_end": win_b,
        "span_ms": round(span_ms, 3),
        "step_start": step_start,
        "step_end": step_end,
        "counts": {
            "calls": len(w_calls),
            "rate_limited": sum(1 for c in w_calls if not c["due"]),
            "offers": len(w_offers),
            "taken": sum(1 for o in w_offers if o.get("taken")),
            "dropped": sum(1 for o in w_offers if o["slot"] is None),
            "publishes": len(w_pubs),
            "slots_used": sorted({p["slot"] for p in w_pubs}),
            "reads": len(w_reads),
            "unread_replacements": len(w_unread),
            "heartbeats": len(w_hbs),
            "claim_transitions": len(w_claims),
            "event_polls": len(w_polls),
            "hist_publishes": len(hist_in),
            "embedding_publishes": len(emb_in),
        },
        "unread_replacements": w_unread,
        "initial_state": {
            "step": init_step,
            "loss": init_loss,
            "published_slot": last_pub["slot"] if last_pub else -1,
            "published_seq": last_pub["seq"] if last_pub else 0,
            "claimed_slot": last_read["slot"] if last_read else -1,
            "viewer_seq": last_read["seq"] if last_read else 0,
            "pending_slots": pending_slots,
            "slot_seqs": slot_seqs,
            "hist_seq": hist_before[-1]["seq"] if hist_before else 0,
            "hist_viewer_seq": hist_read_before[-1]["seq"] if hist_read_before else (hist_before[-1]["seq"] if hist_before else 0),
            "embedding_seq": emb_before[-1]["seq"] if emb_before else 0,
            "embedding_viewer_seq": emb_read_before[-1]["seq"] if emb_read_before else (emb_before[-1]["seq"] if emb_before else 0),
        },
        "watched": w_watched,
        "event_polls": w_polls,
        "conv1_filters": {
            "shape": conv1_shape,
            "layout": "row_major_mosaic_32x3x3_in_6x6_tiles_null_for_4_nan_pad_tiles",
            "snapshots": conv1_out,
        },
        "fc1_weight_hist": {
            "raw_bins": len(hist_out[0]["bins64"]) if hist_out else 64,
            "agg_bins": HIST_AGG_BINS,
            "snapshots": hist_out,
        },
        "embedding": {
            "total_points": total_pts,
            "sample_count": len(sample_idx),
            "sample_indices": sample_idx,
            "classes": 10,
            "snapshots": emb_out,
        },
        "loss_series": {
            "step_start": 1,
            "step_end": step_end,
            "values": step_losses[:step_end],
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, default=None, help="the MNIST cache folder")
    ap.add_argument("--steps", type=int, default=900, help="optimizer steps of the example")
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("trace.json"))
    ap.add_argument("--work", type=Path, default=None,
                    help="folder for the session files and the viewer's logs (default: a new temporary folder)")
    args = ap.parse_args()

    work = args.work or Path(tempfile.mkdtemp(prefix="caliper-ring-"))
    work.mkdir(parents=True, exist_ok=True)
    os.environ["CALIPER_DATA_DIR"] = str(work / "data")
    lat_log, viewer_log = work / "latency.txt", work / "viewer.txt"
    lat_log.unlink(missing_ok=True)

    import torch
    import caliper
    import caliper._ring as ring_mod
    import caliper.live as live_mod
    # Staged build trees (scripts/py_stage.sh) symlink top-level modules, not examples/.
    py_src = Path(__file__).resolve().parents[4] / "python" / "caliper"
    if py_src.is_dir() and str(py_src) not in caliper.__path__:
        caliper.__path__.append(str(py_src))
    from caliper.examples import mnist

    tr = caliper.session(auto_launch=False)
    viewer = tr.launch_viewer(args=["--headless", "--stats", "--latency-log", str(lat_log)], log=str(viewer_log))
    if not tr.wait_attached(15.0):
        print("the headless viewer did not attach", file=sys.stderr)
        viewer.terminate()
        viewer.wait(10)
        return 3
    ring = caliper._session_route.ring

    calls: list[dict] = []
    watched_records: list[dict] = []
    offers: list[dict] = []
    publishes: list[dict] = []
    event_polls: list[dict] = []
    heartbeats: list[int] = []
    claim_transitions: list[dict] = []
    conv1_snaps: list[dict] = []
    hist_snaps: list[dict] = []
    emb_snaps: list[dict] = []
    step_losses: list[float] = []

    claimed_seen: dict = {}
    stamp_to_step: dict[tuple[str, int], int] = {}
    cpu_views: dict[tuple[int, int], tuple] = {}
    main_tid = threading.get_ident()
    show_state: list = [None, False]  # [pending_step or None, recorded_in_call]
    stop_poll = threading.Event()
    poller: threading.Thread | None = None

    def get_cpu_views(seg, slot_idx: int, want_aux: bool = False, stats_len: int = 2) -> tuple:
        key = (id(seg), slot_idx)
        cached = cpu_views.get(key)
        if cached is not None:
            return cached
        payload_t = torch.from_dlpack(seg.payload(slot_idx, "cpu"))
        stats_t = torch.from_dlpack(seg.region("stats", slot_idx, "cpu", [stats_len], "float32"))
        aux_t = None
        if want_aux and seg.aux_count > 0:
            aux_t = torch.from_dlpack(seg.region("aux", slot_idx, "cpu", [seg.aux_count], "float32"))
        cached = (payload_t, stats_t, aux_t)
        cpu_views[key] = cached
        return cached

    def state() -> dict:
        seg = tr.segment(VIEW)
        v = ring._views.get(VIEW)
        r, prev = seg.claims() if seg is not None else (-1, -1)
        pub, seq = seg.published() if seg is not None else (-1, 0)
        return {
            "published": pub,
            "seq": seq,
            "claims": [s for s in (r, prev) if s >= 0],
            "pending": [i for i, _, _ in v.pending] if v is not None else [],
        }

    orig_show = caliper.show
    orig_attached = tr.attached
    orig_due = ring_mod.SnapshotRing.due
    orig_claimed = ring._claimed
    orig_pick = ring_mod.SnapshotRing._pick
    orig_take = ring_mod.SnapshotRing.take
    orig_poll_view = ring_mod.SnapshotRing._poll_view
    orig_ring_close = ring_mod.SnapshotRing.close
    orig_publish = live_mod.SessionTransport.publish

    def hooked_show(t, name="tensor", *a, **kw):
        if name == VIEW and threading.get_ident() == main_tid:
            show_state[0] = len(calls) + 1
            show_state[1] = False
            try:
                return orig_show(t, name, *a, **kw)
            finally:
                show_state[0] = None
                show_state[1] = False
        return orig_show(t, name, *a, **kw)

    def hooked_attached():
        ok = orig_attached()
        if threading.get_ident() == main_tid and show_state[0] is not None and not show_state[1]:
            show_state[1] = True
            watched_records.append({"t": time.monotonic_ns(), "step": show_state[0], "ok": bool(ok)})
        return ok

    def due(self, name, interval, now):
        ok = orig_due(self, name, interval, now)
        if self is ring and name == VIEW:
            calls.append({"t": time.monotonic_ns(), "step": len(calls) + 1, "due": ok, **state()})
        return ok

    def claimed(name):
        got = orig_claimed(name)
        claimed_seen[name] = tuple(got)
        return got

    def pick(self, name, v):
        busy = {"published": v.published, "pending": [i for i, _, _ in v.pending]}
        idx = orig_pick(self, name, v)
        if self is ring and name == VIEW:
            offers.append({
                "t": time.monotonic_ns(),
                "step": len(calls),
                "slot": idx,
                "claims": list(claimed_seen.get(name, ())),
                **busy,
            })
        return idx

    def take(self, name, plan, now):
        is_main_view = self is ring and name == VIEW
        is_tracked_view = self is ring and name in (VIEW, HIST_VIEW, EMB_VIEW)
        enq = [None, None]
        if is_main_view:
            orig_write = plan.write

            def timed_write(slot):
                enq[0] = time.monotonic_ns()
                orig_write(slot)
                enq[1] = time.monotonic_ns()

            plan.write = timed_write
            try:
                got = orig_take(self, name, plan, now)
            finally:
                plan.write = orig_write
        else:
            got = orig_take(self, name, plan, now)

        if is_tracked_view and got:
            step_now = len(calls)
            v = self._views.get(name)
            if v is not None and v.pending:
                stamp_to_step[(name, v.pending[-1][1].stamp_ns)] = step_now
            elif name == VIEW and publishes:
                stamp_to_step[(name, publishes[-1]["stamp"])] = step_now

        if is_main_view and offers and offers[-1]["step"] == len(calls):
            o = offers[-1]
            o["taken"] = bool(got)
            o["copy_enq_start_ns"] = enq[0]
            o["copy_enq_end_ns"] = enq[1]
            v = self._views.get(name)
            stamp = next((m.stamp_ns for i, m, _ in (v.pending if v else ()) if i == o["slot"]), None)
            if stamp is None and publishes and publishes[-1]["slot"] == o["slot"]:
                stamp = publishes[-1]["stamp"]
            o["stamp"] = stamp
        return got

    def poll_view(self, name, v):
        if self is ring and name == VIEW and v.pending:
            before = [(idx, meta.stamp_ns) for idx, meta, _ in v.pending]
            t_poll = time.monotonic_ns()
            src_thread = "publisher" if threading.current_thread().name == "caliper.publish" else "train"
            orig_poll_view(self, name, v)
            remaining = {meta.stamp_ns for _, meta, _ in v.pending}
            for idx, stamp in before:
                done = stamp not in remaining
                event_polls.append({
                    "t": t_poll,
                    "slot": idx,
                    "stamp": stamp,
                    "done": done,
                    "thread": src_thread,
                })
                if not done:
                    break
            return
        orig_poll_view(self, name, v)

    def publish(self, name, slot, meta):
        orig_publish(self, name, slot, meta)
        if self is not tr:
            return
        t_pub = time.monotonic_ns()
        idx = slot.index if hasattr(slot, "index") else int(slot)
        step_now = stamp_to_step.get((name, meta.stamp_ns), len(calls))

        if name == VIEW:
            publishes.append({"t": t_pub, "slot": idx, "seq": meta.seq, "stamp": meta.stamp_ns, "step": step_now})
            seg = self.segment(name)
            if seg is not None:
                p_t, s_t, _ = get_cpu_views(seg, idx, want_aux=False, stats_len=2)
                st_np = s_t.numpy()
                conv1_snaps.append({
                    "seq": meta.seq,
                    "slot": idx,
                    "step": step_now,
                    "stamp": meta.stamp_ns,
                    "pub_t": t_pub,
                    "shape": list(seg.shape),
                    "vmin": float(st_np[0]),
                    "vmax": float(st_np[1]),
                    "payload": p_t.numpy().copy(),
                })
        elif name == HIST_VIEW:
            seg = self.segment(name)
            if seg is not None:
                p_t, s_t, _ = get_cpu_views(seg, idx, want_aux=False, stats_len=2)
                st_np = s_t.numpy()
                hist_snaps.append({
                    "seq": meta.seq,
                    "slot": idx,
                    "step": step_now,
                    "stamp": meta.stamp_ns,
                    "pub_t": t_pub,
                    "vmin": float(st_np[0]),
                    "vmax": float(st_np[1]),
                    "payload": p_t.numpy().copy(),
                })
        elif name == EMB_VIEW:
            seg = self.segment(name)
            if seg is not None:
                p_t, s_t, a_t = get_cpu_views(seg, idx, want_aux=True, stats_len=8)
                emb_snaps.append({
                    "seq": meta.seq,
                    "slot": idx,
                    "step": step_now,
                    "stamp": meta.stamp_ns,
                    "pub_t": t_pub,
                    "payload": p_t.numpy().copy(),
                    "aux": a_t.numpy().copy() if a_t is not None else None,
                    "stats": s_t.numpy().copy(),
                })

    def ring_close(self):
        if self is ring:
            # Stop the shm poller before segments are removed and read all step losses after flush.
            stop_poll.set()
            if poller is not None and poller.is_alive():
                poller.join(timeout=2.0)
            v_loss = self._views.get(LOSS_VIEW)
            seg_loss = tr.segment(LOSS_VIEW)
            if v_loss is not None and seg_loss is not None and v_loss.total > 0 and not step_losses:
                cap = int(v_loss.spec.shape[0])
                total = int(v_loss.total)
                if total <= cap:
                    buf = torch.from_dlpack(seg_loss.region("payload", 0, "cpu", [total], "float32")).numpy().copy()
                else:
                    full = torch.from_dlpack(seg_loss.region("payload", 0, "cpu", [cap], "float32")).numpy().copy()
                    pos = total % cap
                    buf = full[pos:] if pos == 0 else list(full[pos:]) + list(full[:pos])
                step_losses.extend(round(float(x), 5) for x in buf)
            # Release CPU DLPack aliases so segment refcounts drop cleanly.
            cpu_views.clear()
        return orig_ring_close(self)

    def poll_shm() -> None:
        last_hb: int | None = None
        last_state: tuple[int, int, int] | None = None
        while not stop_poll.is_set():
            try:
                client = tr._client
                if client.closed:
                    break
                t0 = time.monotonic_ns()
                pid, age_s = client.viewer()
                t1 = time.monotonic_ns()
                if pid and age_s is not None:
                    t_mid = (t0 + t1) // 2
                    hb_ns = t_mid - round(age_s * 1e9)
                    if last_hb is None or hb_ns - last_hb > 500_000:
                        heartbeats.append(hb_ns)
                        last_hb = hb_ns
                seg = tr.segment(VIEW)
                if seg is not None:
                    t_s = time.monotonic_ns()
                    r, prev = seg.claims()
                    pub, _seq = seg.published()
                    st = (pub, r, prev)
                    if st != last_state:
                        claim_transitions.append({"t": t_s, "pub": pub, "r": r, "prev": prev})
                        last_state = st
            except Exception:
                if tr.closed:
                    break
            time.sleep(0.0005)

    caliper.show = hooked_show
    tr.attached = hooked_attached
    ring._claimed = claimed
    ring_mod.SnapshotRing.due = due
    ring_mod.SnapshotRing._pick = pick
    ring_mod.SnapshotRing.take = take
    ring_mod.SnapshotRing._poll_view = poll_view
    ring_mod.SnapshotRing.close = ring_close
    live_mod.SessionTransport.publish = publish

    load_start = os.getloadavg()
    argv = ["--mode", "attach", "--steps", str(args.steps)]
    if args.data_dir is not None:
        argv += ["--data-dir", str(args.data_dir)]

    rc = 1
    t_start = time.monotonic_ns()
    t_end = t_start
    counters: dict = {}
    try:
        poller = threading.Thread(target=poll_shm, name="caliper.trace.poll", daemon=True)
        poller.start()
        rc = mnist.main(argv)
        t_end = time.monotonic_ns()
        counters = dict(ring.counters)
    finally:
        stop_poll.set()
        if poller is not None and poller.is_alive():
            poller.join(timeout=2.0)
        cpu_views.clear()
        caliper.show = orig_show
        ring._claimed = orig_claimed
        ring_mod.SnapshotRing.due = orig_due
        ring_mod.SnapshotRing._pick = orig_pick
        ring_mod.SnapshotRing.take = orig_take
        ring_mod.SnapshotRing._poll_view = orig_poll_view
        ring_mod.SnapshotRing.close = orig_ring_close
        live_mod.SessionTransport.publish = orig_publish
        # The viewer writes its last stats window and latency samples when it closes.
        if viewer.poll() is None:
            viewer.send_signal(signal.SIGTERM)
            try:
                viewer.wait(20)
            except subprocess.TimeoutExpired:
                viewer.kill()
                viewer.wait(5)

    load_end = os.getloadavg()

    # Attach exact per-step loss onto every conv1.filters call entry.
    for c in calls:
        idx = c["step"] - 1
        if 0 <= idx < len(step_losses):
            c["loss"] = step_losses[idx]

    # Parse viewer latency log and match conv1.filters, fc1.weight.hist, and embedding reads.
    lat_entries: list[tuple[int, float]] = []
    if lat_log.exists():
        for line in lat_log.read_text().splitlines():
            parts = line.split()
            if len(parts) == 2:
                lat_entries.append((int(parts[0]), float(parts[1])))

    reads = match_latency_log(lat_entries, publishes)
    hist_reads = match_latency_log(
        lat_entries,
        [{"stamp": h["stamp"], "seq": h["seq"], "slot": h["slot"]} for h in hist_snaps],
    )
    emb_reads = match_latency_log(
        lat_entries,
        [{"stamp": e["stamp"], "seq": e["seq"], "slot": e["slot"]} for e in emb_snaps],
    )
    conv1_read_by_seq = {r["seq"]: r["t"] for r in reads}
    hist_read_by_seq = {r["seq"]: r["t"] for r in hist_reads}
    emb_read_by_seq = {r["seq"]: r["t"] for r in emb_reads}

    stats = [stats_line(x) for x in viewer_log.read_text().splitlines() if "] stats " in x]

    # Filter heartbeats to the recorded run window (including the immediately preceding heartbeat).
    heartbeats = [h for h in heartbeats if t_start - 30_000_000 <= h <= t_end + 30_000_000]

    win_a, win_b, span_ms = select_window(
        calls, offers, publishes, reads, heartbeats, hist_snaps, emb_snaps, after_step=250
    )
    window = build_window_payload(
        win_a,
        win_b,
        span_ms,
        calls,
        watched_records,
        offers,
        publishes,
        reads,
        heartbeats,
        claim_transitions,
        event_polls,
        step_losses,
        conv1_snaps,
        hist_snaps,
        emb_snaps,
        conv1_read_by_seq,
        hist_read_by_seq,
        emb_read_by_seq,
    )

    watched_ts = [w["t"] for w in watched_records]
    watched_false = sum(1 for w in watched_records if not w["ok"])
    read_seqs = {r["seq"] for r in reads}

    trace = {
        "what": f"Live-streaming snapshot ring trace of {VIEW} (plus real mini-view payloads) while "
                "python -m caliper.examples.mnist trains on MPS with a headless caliper-viewer attached",
        "recorded": time.strftime("%Y-%m-%d"),
        "machine": machine(torch),
        "commit": git_commit(),
        "example": f"python -m caliper.examples.mnist --mode attach --steps {args.steps}",
        "exit": rc,
        "view": VIEW,
        "slots": ring.nslots,
        "rate_hz": 1.0 / ring.default_interval,
        "load_avg_start": [round(x, 2) for x in load_start],
        "load_avg_end": [round(x, 2) for x in load_end],
        "t_start": t_start,
        "t_end": t_end,
        "ring_counters_all_views": counters,
        "counts": {
            "calls": len(calls),
            "rate_limited": sum(1 for c in calls if not c["due"]),
            "offers": len(offers),
            "taken": sum(1 for o in offers if o.get("taken")),
            "dropped": sum(1 for o in offers if o["slot"] is None),
            "published": len(publishes),
            "read": len(reads),
            "unread": sum(1 for p in publishes if p["seq"] not in read_seqs),
            "watched": len(watched_ts),
            "watched_false": watched_false,
            "heartbeats": len(heartbeats),
            "claim_transitions": len(claim_transitions),
            "event_polls": len(event_polls),
            "step_losses": len(step_losses),
        },
        "calls": calls,
        "watched": watched_ts,
        "offers": offers,
        "publishes": publishes,
        "reads": reads,
        "heartbeats": heartbeats,
        "claim_transitions": claim_transitions,
        "step_losses": step_losses,
        "viewer_stats": stats,
        "window": window,
    }
    raw = json.dumps(trace, separators=(",", ":"), allow_nan=False) + "\n"
    args.out.write_text(raw)
    print(
        json.dumps(trace["counts"]),
        f"window=[{window['step_start']}..{window['step_end']}, {window['span_ms']}ms]",
        f"bytes={len(raw)}",
        f"load {load_start[0]:.2f} -> {load_end[0]:.2f}",
    )
    return rc


if __name__ == "__main__":
    sys.exit(main())
