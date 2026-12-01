#!/usr/bin/env python3
"""Build the docs animations from their recorded traces, and encode their renders.

    python docs/assets/animations/build.py                      # both compositions from the traces
    npx --yes hyperframes@0.10.4 render docs/assets/animations/<name> --format png-sequence -o <frames>
    python docs/assets/animations/build.py --encode <name> <frames>

`<name>` is `zero-copy-handoff` or `snapshot-ring`. Each folder holds the recorder (`record.py`), its trace
(`trace.json`), its composition generator (`compose.py`), and the HyperFrames composition (`index.html`). The encode
step writes `<name>.mp4` (H.264), `<name>.webm` (VP9), and `<name>.png` (the poster) next to this script, each kept
under 500 KB.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FPS = 30

# Encoding parameters tuned so dense 1600x900 technical diagrams stay crisp and strictly under 500 KB.
ENCODE_CFG = {
    "zero-copy-handoff": {"mp4_crf": "26", "webm_crf": "40", "poster_frame": 194},
    "snapshot-ring": {"mp4_crf": "29", "webm_crf": "44", "poster_frame": 354},
}


def _load_compose(folder_name: str):
    path = HERE / folder_name / "compose.py"
    spec = importlib.util.spec_from_file_location(f"anim_{folder_name.replace('-', '_')}", path)
    if spec is None or spec.loader is None:
        sys.exit(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_all() -> None:
    zc = _load_compose("zero-copy-handoff")
    sr = _load_compose("snapshot-ring")
    zc.build_zero_copy()
    sr.build_ring()


def encode(name: str, frames: Path) -> None:
    """MP4 (H.264, yuv420p, faststart), WebM (VP9), and a PNG poster from a HyperFrames PNG sequence."""
    if name not in ENCODE_CFG:
        sys.exit(f"unknown animation {name!r}; expected one of {sorted(ENCODE_CFG)}")
    cfg = ENCODE_CFG[name]
    pngs = sorted(frames.glob("*.png"))
    if not pngs:
        sys.exit(f"no PNG frames in {frames}")
    m = re.fullmatch(r"(.*?)(\d+)\.png", pngs[0].name)
    if not m:
        sys.exit(f"unexpected frame filename {pngs[0].name}")
    prefix, number = m.groups()
    src = [
        "-framerate", str(FPS),
        "-start_number", str(int(number)),
        "-i", str(frames / f"{prefix}%0{len(number)}d.png"),
    ]
    mp4, webm, poster = HERE / f"{name}.mp4", HERE / f"{name}.webm", HERE / f"{name}.png"
    gop = str(FPS * 10)

    def run(args: list[str]) -> None:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], check=True)

    run([
        *src, "-c:v", "libx264", "-preset", "veryslow", "-crf", cfg["mp4_crf"],
        "-tune", "animation", "-pix_fmt", "yuv420p", "-g", gop, "-movflags", "+faststart", "-an", str(mp4),
    ])
    run([
        *src, "-c:v", "libvpx-vp9", "-crf", cfg["webm_crf"], "-b:v", "0", "-cpu-used", "1",
        "-row-mt", "1", "-lag-in-frames", "25", "-auto-alt-ref", "1", "-pix_fmt", "yuv420p",
        "-g", gop, "-an", str(webm),
    ])
    p_idx = min(len(pngs) - 1, int(cfg["poster_frame"]))
    shutil.copyfile(pngs[p_idx], poster)
    for f in (mp4, webm, poster):
        print(f"{f.name}: {f.stat().st_size:,} bytes ({f.stat().st_size / 1024:.1f} KiB)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--encode", nargs=2, metavar=("NAME", "FRAMES"),
        help="encode a rendered PNG sequence into the MP4, WebM, and poster",
    )
    args = ap.parse_args()
    os.chdir(ROOT)  # the resolver reads files with git show
    if args.encode:
        encode(args.encode[0], Path(args.encode[1]))
        return 0
    build_all()
    return 0


if __name__ == "__main__":
    sys.exit(main())
