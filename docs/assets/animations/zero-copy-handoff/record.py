"""Record the stages of one MPS tensor's path from PyTorch to Caliper's renderer.

    CALIPER_METAL_STATS=1 PYTHONPATH=<build>/py python docs/assets/animations/zero-copy-handoff/record.py \
        --data-dir <MNIST cache> --out docs/assets/animations/zero-copy-handoff/trace.json

The script trains the PyTorch MNIST model of `caliper.examples.mnist` (the same `Net`, Adadelta and data) on MPS. After
each optimizer step it hands `fc1.weight` (128 x 9216 float32) to the Caliper Embed view call on an offscreen canvas
and draws one frame. The view call gives the tensor's `MTLBuffer` to the tensor bridge as an imported allocation,
and the Metal renderer colormaps that buffer in place into the view's texture.

Each frame records these durations:

- `step_gpu_ms`: forward, loss, backward and the Adadelta step on torch's queue, between two `torch.mps.Event`
  records with timing (PyTorch's own MPS timer).
- `drain_ms`: the CPU wait in `torch.mps.synchronize()`, the drain rung of the sync ladder. The Python view call
  passes no stream, so the bytes are complete before the handoff.
- `handoff_ms`: the CPU time from the drain to the return of the view call: the DLPack export of the tensor, then
  the view call's validation, import lookup, and the encode and commit of the colormap pass. `core_view_ms` is the
  view call alone, as the core measures it.
- `gpu_update_ms`, `gpu_frame_ms`: GPU times of the colormap pass and of the frame pass, from the command buffers'
  `GPUStartTime` and `GPUEndTime` (`CALIPER_METAL_STATS`, read with `frame_stats(reset=True)` once per frame).
- `copies`, `copy_bytes`: the renderer's copy counters for the frame, and the view's own counters.

The trace keeps every frame, the medians and 95th percentiles, the machine, the versions and the load average. After
the recorded frames, one more frame with the colormap range of the trained weights gives the texture image.
`build.py` turns the trace into the HyperFrames composition. The run needs a quiet machine and runs no window.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import caliper
from caliper import _native
from caliper.examples import mnist

VIEW = "fc1.weight"
CROP = 1024          # texture columns kept in the image, at 1:1


def ms(ns: int) -> float:
    return ns / 1e6


def pct(values: list[float], q: float) -> float:
    v = sorted(values)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


def summary(rows: list[dict], key: str) -> dict:
    v = [r[key] for r in rows if r.get(key) is not None]
    return {"median": statistics.median(v), "p95": pct(v, 0.95), "min": min(v), "max": max(v), "n": len(v)}


def machine() -> dict:
    def sysctl(name: str) -> str:
        return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True).stdout.strip()

    return {"chip": sysctl("machdep.cpu.brand_string"), "macos": platform.mac_ver()[0],
            "python": platform.python_version(), "torch": torch.__version__}


def git_commit() -> str:
    root = Path(__file__).resolve().parents[4]
    out = subprocess.run(["git", "-C", str(root), "rev-parse", "--short=9", "HEAD"], capture_output=True, text=True)
    return out.stdout.strip()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, default=mnist.DEFAULT_DATA_DIR, help="the MNIST cache folder")
    ap.add_argument("--warmup", type=int, default=40, help="frames run before the recorded ones")
    ap.add_argument("--frames", type=int, default=400, help="frames recorded")
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("trace.json"))
    ap.add_argument("--image", type=Path, default=Path(__file__).with_name("assets") / "texture-crop.png",
                    help="where columns 0 to 1023 of the last frame's texture readback go, at 1:1")
    args = ap.parse_args()
    if os.environ.get("CALIPER_METAL_STATS") is None:
        print("set CALIPER_METAL_STATS=1 so the renderer records GPU times", file=sys.stderr)
        return 2
    if not torch.backends.mps.is_available():
        print("this trace needs an MPS device", file=sys.stderr)
        return 2

    torch.manual_seed(1)
    dev = torch.device("mps")
    train_loader, _, _ = mnist.load_mnist(args.data_dir, batch_size=64, test_batch_size=1000)
    model = mnist.Net().to(dev)
    opt = torch.optim.Adadelta(model.parameters(), lr=1.0)
    w = model.fc1.weight
    # The colormap range: the initial weights' range, read once before the recorded frames.
    lo, hi = (float(x) for x in torch.aminmax(w.detach()))

    load_start = os.getloadavg()
    data_dir = tempfile.mkdtemp(prefix="caliper-trace-")
    core = _native.Core(data_dir)
    core.open_offscreen(1280, 800)
    cmap = caliper.CMAPS["greys"]
    start, stop = torch.mps.Event(enable_timing=True), torch.mps.Event(enable_timing=True)

    rows: list[dict] = []
    batches = iter(train_loader)
    total = args.warmup + args.frames
    for i in range(total):
        data, target = next(batches)
        data, target = data.to(dev), target.to(dev)
        torch.mps.synchronize()
        if i >= args.warmup:
            core.frame_stats(True)                  # the window starts empty for this frame
        t0 = time.perf_counter_ns()
        start.record()
        output = model(data)
        loss = F.nll_loss(output, target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        stop.record()
        t1 = time.perf_counter_ns()
        torch.mps.synchronize()
        t2 = time.perf_counter_ns()
        core.view_tensor(VIEW, w.detach().__dlpack__(), 0, cmap, lo, hi, 0)
        t3 = time.perf_counter_ns()
        core.frame()
        t4 = time.perf_counter_ns()
        if i < args.warmup:
            continue
        # The completion handlers that record GPU times run on Metal's threads after the frame's wait returns.
        deadline = time.perf_counter() + 0.05
        fs = core.frame_stats(False)
        while (fs.get("gpu_update_n", 0) < 1 or fs.get("gpu_frame_n", 0) < 1) and time.perf_counter() < deadline:
            time.sleep(0.0002)
            fs = core.frame_stats(False)
        vi = core.view_info(VIEW)
        rows.append({
            "frame": i - args.warmup, "step": i + 1,
            "encode_ms": ms(t1 - t0), "drain_ms": ms(t2 - t1), "step_gpu_ms": start.elapsed_time(stop),
            "handoff_ms": ms(t3 - t2), "core_view_ms": vi["last_update_ms"], "frame_cpu_ms": ms(t4 - t3),
            "gpu_update_ms": fs["gpu_update_ms_p50"] if fs.get("gpu_update_n") == 1 else None,
            "gpu_frame_ms": fs["gpu_frame_ms_p50"] if fs.get("gpu_frame_n") == 1 else None,
            "copies": fs["copies"], "copy_bytes": fs["copy_bytes"],
            "view_last_copies": vi["last_copies"], "view_last_copy_bytes": vi["last_copy_bytes"],
            "path": vi["path"], "imported": bool(vi["imported"]),
        })
    vi = core.view_info(VIEW)
    # The image: one more frame, not measured, with the colormap range of the trained weights.
    lo_img, hi_img = (float(x) for x in torch.aminmax(w.detach()))
    core.view_tensor(VIEW, w.detach().__dlpack__(), 0, cmap, lo_img, hi_img, 0)
    core.frame()
    pixels = core.view_readback(VIEW)
    load_end = os.getloadavg()
    core.close()

    args.image.parent.mkdir(parents=True, exist_ok=True)
    from PIL import Image
    Image.fromarray(np.ascontiguousarray(pixels[:, :CROP, :3])).save(args.image)

    keys = ["encode_ms", "drain_ms", "step_gpu_ms", "handoff_ms", "core_view_ms", "frame_cpu_ms",
            "gpu_update_ms", "gpu_frame_ms"]
    trace = {
        "what": "Stages of fc1.weight from PyTorch's MPS buffer to Caliper's offscreen canvas, one frame per step",
        "recorded": time.strftime("%Y-%m-%d"),
        "machine": machine(), "commit": git_commit(),
        "load_avg_start": [round(x, 2) for x in load_start], "load_avg_end": [round(x, 2) for x in load_end],
        "tensor": {"name": VIEW, "shape": list(w.shape), "dtype": "float32",
                   "bytes": w.numel() * w.element_size(), "device": "mps", "colormap": "greys",
                   "vmin": lo, "vmax": hi, "texture": [int(pixels.shape[1]), int(pixels.shape[0])],
                   "image": {"file": args.image.name, "columns": [0, CROP - 1], "vmin": lo_img, "vmax": hi_img}},
        "route": {"call": "Caliper Embed view call (caliper_core_view_tensor)", "path": vi["path"],
                  "imported": bool(vi["imported"]), "updates": vi["updates"], "creates": vi["creates"],
                  "view_copies": vi["copies"], "view_copy_bytes": vi["copy_bytes"],
                  "sync": "drain (torch.mps.synchronize before the view call)",
                  "canvas": "offscreen 1280 x 800, waits for each frame"},
        "warmup": args.warmup,
        "summary": {k: summary(rows, k) for k in keys},
        "copies_total": sum(r["copies"] for r in rows), "copy_bytes_total": sum(r["copy_bytes"] for r in rows),
        "frames": rows,
    }
    args.out.write_text(json.dumps(trace, indent=1) + "\n")
    s = trace["summary"]
    print(f"{len(rows)} frames  path={vi['path']}  copies={trace['copies_total']} "
          f"bytes={trace['copy_bytes_total']}  load {load_start[0]:.2f} -> {load_end[0]:.2f}")
    for k in keys:
        print(f"  {k:14s} median {s[k]['median']:.4f}  p95 {s[k]['p95']:.4f}  n {s[k]['n']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
