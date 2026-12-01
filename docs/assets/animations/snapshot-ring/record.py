"""Record the snapshot ring of one view while the canonical MNIST example trains.

    PYTHONPATH=<build>/py python docs/assets/animations/snapshot-ring/record.py \
        --data-dir <MNIST cache> --steps 900 --out docs/assets/animations/snapshot-ring/trace.json

The script runs `caliper.examples.mnist.main(["--mode", "attach", ...])` without changes. Before the example asks
for its session, the script opens that session and attaches a headless `caliper-viewer` with `--stats` and
`--latency-log`, so the example finds a viewer and opens no window. The session files go to a new temporary folder
(`CALIPER_DATA_DIR`), never to Caliper's own data folder.

The script follows the `conv1.filters` view, which the example updates with `caliper.show` once per step. It wraps
calls of the session's snapshot ring and transport and records, with `time.monotonic_ns()`:

- `calls`: every `caliper.show` of the view, with the step, whether the 60 Hz rate limit let it through, and the
  slot state at that moment (the last published slot, the viewer's claims, the slots whose GPU copy is pending).
- `offers`: every call that the rate limit let through, with the slot the ring picked, or a drop when the published
  slot, the viewer's claims and the pending slots left no free slot.
- `publishes`: every completed snapshot that the ring published, with its slot, sequence number and stamp.
- `reads`: every snapshot of the view that the viewer applied. The viewer's latency log gives the apply time and
  the latency, and their difference matches the stamp of one published snapshot.

The viewer's own stats lines (2 s windows) go into the trace too. `build.py` turns the trace into the HyperFrames
composition.
"""
from __future__ import annotations

import argparse
import bisect
import json
import os
import platform
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

VIEW = "conv1.filters"


def machine(torch) -> dict:
    def sysctl(name: str) -> str:
        return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True).stdout.strip()

    return {"chip": sysctl("machdep.cpu.brand_string"), "macos": platform.mac_ver()[0],
            "python": platform.python_version(), "torch": torch.__version__}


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
    from caliper.examples import mnist

    tr = caliper.session(auto_launch=False)
    viewer = tr.launch_viewer(args=["--headless", "--stats", "--latency-log", str(lat_log)], log=str(viewer_log))
    if not tr.wait_attached(15.0):
        print("the headless viewer did not attach", file=sys.stderr)
        return 3
    ring = caliper._session_route.ring

    calls: list[dict] = []
    offers: list[dict] = []
    publishes: list[dict] = []
    claimed_seen: dict = {}

    def state() -> dict:
        seg = tr.segment(VIEW)
        v = ring._views.get(VIEW)
        r, prev = seg.claims() if seg is not None else (-1, -1)
        pub, seq = seg.published() if seg is not None else (-1, 0)
        return {"published": pub, "seq": seq, "claims": [s for s in (r, prev) if s >= 0],
                "pending": [i for i, _, _ in v.pending] if v is not None else []}

    orig_due = ring_mod.SnapshotRing.due

    def due(self, name, interval, now):
        ok = orig_due(self, name, interval, now)
        if self is ring and name == VIEW:
            calls.append({"t": time.monotonic_ns(), "step": len(calls) + 1, "due": ok, **state()})
        return ok

    orig_claimed = ring._claimed

    def claimed(name):
        got = orig_claimed(name)
        claimed_seen[name] = tuple(got)
        return got

    orig_pick = ring_mod.SnapshotRing._pick

    def pick(self, name, v):
        busy = {"published": v.published, "pending": [i for i, _, _ in v.pending]}
        idx = orig_pick(self, name, v)
        if self is ring and name == VIEW:
            offers.append({"t": time.monotonic_ns(), "step": len(calls), "slot": idx,
                           "claims": list(claimed_seen.get(name, ())), **busy})
        return idx

    orig_take = ring_mod.SnapshotRing.take

    def take(self, name, plan, now):
        got = orig_take(self, name, plan, now)
        if self is ring and name == VIEW and offers and offers[-1]["step"] == len(calls):
            o = offers[-1]
            o["taken"] = bool(got)
            v = self._views.get(name)
            stamp = next((m.stamp_ns for i, m, _ in (v.pending if v else ()) if i == o["slot"]), None)
            if stamp is None and publishes and publishes[-1]["slot"] == o["slot"]:
                stamp = publishes[-1]["stamp"]
            o["stamp"] = stamp
        return got

    orig_publish = live_mod.SessionTransport.publish

    def publish(self, name, slot, meta):
        orig_publish(self, name, slot, meta)
        if self is tr and name == VIEW:
            publishes.append({"t": time.monotonic_ns(), "slot": slot.index, "seq": meta.seq,
                              "stamp": meta.stamp_ns})

    ring._claimed = claimed
    ring_mod.SnapshotRing.due = due
    ring_mod.SnapshotRing._pick = pick
    ring_mod.SnapshotRing.take = take
    live_mod.SessionTransport.publish = publish

    load_start = os.getloadavg()
    argv = ["--mode", "attach", "--steps", str(args.steps)]
    if args.data_dir is not None:
        argv += ["--data-dir", str(args.data_dir)]
    t_start = time.monotonic_ns()
    rc = mnist.main(argv)
    t_end = time.monotonic_ns()
    load_end = os.getloadavg()
    counters = dict(ring.counters)

    # The viewer writes its last stats window and latency samples when it closes.
    viewer.send_signal(signal.SIGTERM)
    viewer.wait(20)

    # The log prints the latency to 0.1 microseconds, thus a stamp matches within 100 ns. The stamps of different
    # views lie microseconds apart.
    stamps = sorted(p["stamp"] for p in publishes)
    by_stamp = {p["stamp"]: p for p in publishes}
    reads = []
    for line in lat_log.read_text().splitlines():
        t_s, lat_s = line.split()
        t = int(t_s)
        stamp = t - round(float(lat_s) * 1e6)
        i = bisect.bisect_left(stamps, stamp)
        near = min((stamps[j] for j in (i - 1, i) if 0 <= j < len(stamps)), key=lambda s: abs(s - stamp),
                   default=None)
        if near is not None and abs(near - stamp) <= 100:
            hit = by_stamp[near]
            reads.append({"t": t, "seq": hit["seq"], "slot": hit["slot"], "latency_ms": float(lat_s)})
    stats = [stats_line(x) for x in viewer_log.read_text().splitlines() if "] stats " in x]

    trace = {
        "what": f"The snapshot ring of the {VIEW} view while python -m caliper.examples.mnist trains, "
                "with a headless caliper-viewer attached to its live session",
        "recorded": time.strftime("%Y-%m-%d"), "machine": machine(torch), "commit": git_commit(),
        "example": f"python -m caliper.examples.mnist --mode attach --steps {args.steps}",
        "exit": rc, "view": VIEW, "slots": ring.nslots, "rate_hz": 1.0 / ring.default_interval,
        "load_avg_start": [round(x, 2) for x in load_start], "load_avg_end": [round(x, 2) for x in load_end],
        "t_start": t_start, "t_end": t_end, "ring_counters_all_views": counters,
        "counts": {"calls": len(calls), "offers": len(offers),
                   "taken": sum(1 for o in offers if o.get("taken")),
                   "dropped": sum(1 for o in offers if o["slot"] is None),
                   "published": len(publishes), "read": len(reads)},
        "calls": calls, "offers": offers, "publishes": publishes, "reads": reads, "viewer_stats": stats,
    }
    args.out.write_text(json.dumps(trace, separators=(",", ":")) + "\n")
    print(json.dumps(trace["counts"]), f"load {load_start[0]:.2f} -> {load_end[0]:.2f}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
