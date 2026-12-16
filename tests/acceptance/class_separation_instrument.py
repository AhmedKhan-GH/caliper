#!/usr/bin/env python3
"""Automated acceptance test for the Class Separation blueprint instrument in examples/mnist/.

Drives the hidden Caliper App through ``caliper-mcp`` on the built-in MNIST
demo workspace (``examples/mnist/``):

1. Copies ``examples/mnist/{demo.toml,mnist.py,instruments/,pieces/}`` into an
   isolated workspace and opens the ``class_separation`` instrument via
   ``instrument_open``.
2. Starts ``mnist.py --lr 0.1 --probe-every 2 --steps 120 --seed 1`` (which
   delegates to canonical ``caliper.examples.mnist.main``) and waits until
   probe frames populate ``StepHistory``, then pauses the run.
3. Visits every kept cursor step in both directions. Checks the probe values,
   native panel frames, and the untrained model at step 0.
4. Verifies both UI panels (``class_projection`` and ``digit_inspector``) report
   ``state == "ready"`` and ``error is None``, verifies ``review.status`` and
   zero UI-piece / foreign approval cards, and verifies ``capture_frame``
   produces non-blank RGBA pixels.

Usage:
    python tests/acceptance/class_separation_instrument.py [<capture_dir>]
        [--app <caliper>] [--mcp <caliper-mcp>] [--python <python>]
        [--data-dir <mnist_cache>] [--work <work_dir>] [--ctest]
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import signal
import struct
import subprocess
import sys
import time
import zlib
from pathlib import Path
from queue import Queue
from selectors import EVENT_READ, DefaultSelector
from threading import Thread

import numpy as np

from mnist_history import HISTORY_STEPS, check_kept_steps, check_ui_data
from mnist_exemplars import decode_values

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from caliper._env_gen import (  # noqa: E402
    CALIPER_AGENT_OFFLINE,
    CALIPER_API,
    CALIPER_AUTOLAUNCH,
    CALIPER_DATA_DIR,
    CALIPER_EXIT_AFTER,
    CALIPER_FRAME_LOG,
    CALIPER_HIDDEN,
    CALIPER_INSTRUMENT_PATH,
    CALIPER_MNIST_DATA_DIR,
    CALIPER_RUN_PYTHON,
    CALIPER_TEST_APPROVALS,
    CALIPER_TEST_BLUEPRINT_UI,
    CALIPER_USER_INSTRUMENTS_DIR,
    CALIPER_WINDOW_SIZE,
    CALIPER_WORKSPACE,
)

EXAMPLE_DIR = ROOT / "examples" / "mnist"
DIRECT_PROBE_PREFIX = "live:probe.class_separation."
DEFAULT_DATA_DIR = Path(
    os.environ.get(CALIPER_MNIST_DATA_DIR, str(Path.home() / ".cache" / "caliper" / "mnist"))
).expanduser()

PLACES = {"caliper": "caliper", "caliper-mcp": "src/builder/mcp/caliper-mcp"}
META = {
    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
    "io.modelcontextprotocol/clientCapabilities": {},
    "io.modelcontextprotocol/clientInfo": {"name": "class-separation-acceptance", "version": "1"},
}
MCP_CARDS = {
    "blueprint_new", "blueprint_open", "instrument_open", "source_patch", "run_start", "run_pause", "run_set_param", "run_fork", "run_stop",
    "piece_update", "state_create", "state_set", "panel_create", "panel_patch",
    "program_create", "source_add", "layout_place", "layout_set", "control_create",
    "control_patch", "cursor_set", "selection_set", "intervene_set", "intervene_clear",
    "program_remove", "panel_remove", "instrument_save",
}


class Skip(Exception):
    pass


class Fail(Exception):
    pass


def record_app_log(app: subprocess.Popen, path: Path, ui_events: Queue[str | None]) -> None:
    assert app.stdout is not None
    exit_reader, exit_writer = os.pipe()
    try:
        with (
            app.stdout, os.fdopen(exit_reader, "rb") as exited, os.fdopen(exit_writer, "wb") as wake,
            path.open("wb") as log, DefaultSelector() as events,
        ):
            def signal_app_exit():
                # Wake the reader even if a child of the app still holds the output pipe.
                try:
                    app.wait()
                finally:
                    wake.close()

            events.register(app.stdout, EVENT_READ)
            events.register(exited, EVENT_READ)
            Thread(target=signal_app_exit, daemon=True).start()
            partial = b""
            while any(key.fileobj is app.stdout for key, _ in events.select()):
                chunk = app.stdout.read1(65536)
                if not chunk:
                    break
                log.write(chunk)
                log.flush()
                *lines, partial = (partial + chunk).split(b"\n")
                for line in lines:
                    if line.startswith((b"[ui] touch ", b"[ui] stopped:")) or line == b"[ui] done":
                        ui_events.put(line.decode("utf-8", errors="replace"))
    finally:
        ui_events.put(None)


def wait_for_ui(app: subprocess.Popen, ui_events: Queue[str | None], expected: str) -> None:
    event = ui_events.get()
    if event is not None and event.startswith("[ui] stopped:"):
        raise Fail(f"waiting for {expected}: {event}")
    if app.poll() is not None:
        raise Fail(f"caliper exited ({app.returncode}) while waiting for {expected}")
    if event is None:
        raise Fail(f"caliper closed its output while waiting for {expected}")
    if event == "[ui] done" and event != expected:
        raise Fail(f"the UI script completed before {expected}")
    if event != expected:
        raise Fail(f"expected {expected}, got {event}")


def find_built(name: str) -> str | None:
    rel = PLACES[name]
    for folder in ("cmake-build-release", "cmake-build-debug", "build"):
        p = ROOT / folder / rel
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    return None


def stop_proc(p: subprocess.Popen | None) -> None:
    if p is None or p.poll() is not None:
        return
    p.terminate()
    try:
        p.wait(timeout=10)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait(timeout=5)


def pids_of(script: Path) -> set[int]:
    out = subprocess.run(["ps", "-Ao", "pid=,args="], capture_output=True, text=True).stdout
    target = str(script.resolve())
    found: set[int] = set()
    for line in out.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and parts[0].isdigit() and target in parts[1]:
            found.add(int(parts[0]))
    return found


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _unfilter_png_scanlines(raw: bytes, w: int, h: int, bpp: int) -> bytes:
    """Reconstruct raw RGB/RGBA pixel bytes by unfiltering PNG scanlines (types 0..4)."""
    stride = w * bpp
    out = bytearray(h * stride)
    prev = bytearray(stride)
    pos = 0
    for y in range(h):
        ftype = raw[pos]
        pos += 1
        row_in = raw[pos:pos + stride]
        pos += stride
        row = bytearray(stride)
        if ftype == 0:
            row[:] = row_in
        elif ftype == 1:
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                row[i] = (row_in[i] + a) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                row[i] = (row_in[i] + prev[i]) & 0xFF
        elif ftype == 3:
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                row[i] = (row_in[i] + ((a + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                row[i] = (row_in[i] + pr) & 0xFF
        else:
            raise Fail(f"unsupported PNG filter type: {ftype}")
        out[y * stride:(y + 1) * stride] = row
        prev = row
    return bytes(out)


def inspect_png_rgba(png_bytes: bytes) -> tuple[int, int, int, int]:
    """Validate PNG bytes and return (width, height, color_type, distinct_rgb_pixels)."""
    if png_bytes[:8] != b"\x89PNG\r\n\x1a\n":
        raise Fail("capture_frame did not return valid PNG bytes")
    pos, idat, hdr = 8, [], None
    while pos < len(png_bytes):
        n, tag = struct.unpack(">I4s", png_bytes[pos:pos + 8])
        if tag == b"IHDR":
            hdr = struct.unpack(">IIBBBBB", png_bytes[pos + 8:pos + 21])
        elif tag == b"IDAT":
            idat.append(png_bytes[pos + 8:pos + 8 + n])
        pos += 12 + n
    if hdr is None:
        raise Fail("captured PNG lacks IHDR")
    w, h, depth, ctype, _, _, interlace = hdr
    if depth != 8 or ctype not in (2, 6) or interlace:
        raise Fail(f"unsupported PNG header: {hdr}")
    bpp = 3 if ctype == 2 else 4
    stride = w * bpp
    raw = zlib.decompress(b"".join(idat))
    if len(raw) != h * (stride + 1):
        raise Fail(f"unexpected decompressed PNG size: {len(raw)} vs {h * (stride + 1)}")
    pixels: bytes
    try:
        import io
        from PIL import Image  # type: ignore[import-not-found]
        with Image.open(io.BytesIO(png_bytes)) as im:
            pixels = im.convert("RGB").tobytes()
            bpp = 3
    except Exception:
        pixels = _unfilter_png_scanlines(raw, w, h, bpp)
    total_px = w * h
    step_px = max(1, total_px // 16384)
    distinct_colors = {
        pixels[i:i + 3] for i in range(0, total_px * bpp, step_px * bpp)
    }
    return w, h, ctype, len(distinct_colors)


class McpClient:
    def __init__(self, argv: list[str], env: dict[str, str]):
        self.p = subprocess.Popen(
            argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, env=env,
        )
        self.n = 0

    def request(self, method: str, params: dict) -> dict:
        self.n += 1
        body = dict(params, _meta=META)
        assert self.p.stdin is not None and self.p.stdout is not None
        self.p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": self.n, "method": method, "params": body}) + "\n")
        self.p.stdin.flush()
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise Fail("caliper-mcp closed its output")
            msg = json.loads(line)
            if msg.get("id") == self.n and "method" not in msg:
                return msg

    def call(self, tool: str, arguments: dict) -> dict:
        r = self.request("tools/call", {"name": tool, "arguments": arguments})
        if "result" not in r:
            raise Fail(f"{tool}: {r}")
        return r["result"]

    def close(self) -> None:
        if self.p.stdin is not None:
            try:
                self.p.stdin.close()
            except Exception:
                pass
        if self.p.stdout is not None:
            try:
                self.p.stdout.close()
            except Exception:
                pass


class AgentSession:
    def __init__(self, mcp: McpClient, approvals: Path, transcript):
        self.mcp = mcp
        self.approvals = approvals
        self.transcript = transcript
        self.cursor = 0

    def call_raw(self, tool: str, args: dict | None = None, *, allow_error: bool = False) -> dict:
        args = args or {}
        if tool in MCP_CARDS:
            with open(self.approvals, "a", encoding="utf-8") as f:
                f.write(f"approve {tool.replace('_', '.', 1)} mcp\n")
        r = self.mcp.call(tool, args)
        self.transcript.write(json.dumps({"tool": tool, "args": args, "error": bool(r.get("isError"))}) + "\n")
        self.transcript.flush()
        if r.get("isError") and not allow_error:
            if "program.compiler_unavailable" in json.dumps(r):
                raise Skip("build has no WGSL compiler library (CALIPER_WGSL_FROM_SOURCE=ON)")
            raise Fail(f"{tool} failed: {json.dumps(r)[:900]}")
        return r

    def call(self, tool: str, args: dict | None = None, *, allow_error: bool = False) -> dict:
        r = self.call_raw(tool, args, allow_error=allow_error)
        return r.get("structuredContent", {}) if not r.get("isError") else r

    def pace(self, seconds: float = 0.2) -> None:
        b = self.call("events_wait", {"cursor": self.cursor, "timeout_s": seconds})
        self.cursor = b.get("cursor", self.cursor)

    def until(self, what: str, pred, limit: float = 90.0):
        end = time.monotonic() + limit
        while True:
            val = pred()
            if val:
                return val
            if time.monotonic() > end:
                raise Fail(f"{what}: timed out after {limit:.0f} s")
            self.pace(0.2)

    def runs(self) -> dict[str, dict]:
        return {r["id"]: r for r in self.call("run_list", {}).get("runs", [])}

    def run_step(self, run_id: str) -> int:
        return int(self.call("run_state", {"run": run_id}).get("step") or 0)


def check_ui_panel_ready(s: AgentSession, panel_id: str, expected_digit: int | None = None,
                         *, panel_data: dict | None = None) -> dict:
    pd = panel_data if panel_data is not None else s.call("panel_data", {"panel": panel_id})
    data = pd.get("data") or {}
    ui_piece = data.get("ui_piece")
    if not isinstance(ui_piece, dict):
        raise Fail(f"panel {panel_id} missing ui_piece block: {json.dumps(pd)[:600]}")
    if ui_piece.get("state") != "ready":
        raise Fail(f"panel {panel_id} expected state == 'ready', got: {ui_piece.get('state')!r} ({ui_piece.get('error')})")
    if ui_piece.get("error") is not None:
        raise Fail(f"panel {panel_id} reported non-null error: {ui_piece.get('error')}")
    if expected_digit is not None:
        states = data.get("states") or {}
        if states.get("selected_digit") != expected_digit:
            raise Fail(f"panel {panel_id} expected selected_digit == {expected_digit}, got {states}")
    return ui_piece


def check_probe_history(s: AgentSession, data_dir: Path, frame_log: Path, *,
                        finished_step: int | None = None, first_step: int = 0) -> list[int]:
    import torch
    from torchvision import datasets, transforms

    from caliper.examples.mnist import MNIST_MEAN, MNIST_STD, Net

    frame_start = frame_log.stat().st_size
    # Reproduce the seeded initial model on CPU and apply the demo's input normalization.
    test_set = datasets.MNIST(data_dir, train=False, download=False)
    digit = 259
    pixels = test_set.data[digit].numpy().astype(np.float32).ravel() / 255.0
    labels = test_set.targets[:512].numpy()
    raw_probe = test_set.data[:512, None].to(torch.float32) / 255.0
    probe = transforms.Normalize(MNIST_MEAN, MNIST_STD)(raw_probe)
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.manual_seed(1)
        untrained = Net().eval()(probe).numpy()

    def tensor_values(data, slot, shape):
        tensor = data["tensors"].get(slot)
        if not tensor or tensor.get("truncated") or tensor["shape"] != shape:
            raise Fail(f"invalid {slot} tensor at cursor {data['step']}: {str(tensor)[:200]}")
        values = decode_values(tensor["values"])
        if values.size != np.prod(shape) or not np.isfinite(values).all():
            raise Fail(f"incomplete {slot} tensor at cursor {data['step']}")
        return values.reshape(shape)

    def probe_frame(panel_id, target):
        result = s.call("panel_data", {"panel": panel_id})
        check_ui_panel_ready(s, panel_id, digit, panel_data=result)
        data = result["data"]
        sources = {item["slot"]: item for item in data["bound_sources"]}
        slots = ["labels", "logits", "trajectory"]
        if panel_id == "digit_inspector":
            slots += ["image_top", "image_bot"]
        if result["error"] is not None or not result["source_gate"]["complete"] or any(
            sources[slot]["state"] != "ready" for slot in slots
        ):
            raise Fail(f"{panel_id} has no complete input at cursor {target}: {sources}")
        probe_step = sources["logits"]["step"]
        if (data["step"] != target or probe_step is None or probe_step != sources["trajectory"]["step"]
                or not 0 <= probe_step <= target):
            raise Fail(f"{panel_id} has wrong probe at cursor {target}: {sources}")
        logits = tensor_values(data, "logits", [512, 10])
        np.testing.assert_array_equal(tensor_values(data, "labels", [512]), labels)
        steps, classes = data["tensors"]["trajectory"]["shape"]
        if classes != 10 or not 1 <= steps <= 512:
            raise Fail(f"invalid trajectory shape at cursor {target}: {(steps, classes)}")
        trajectory = tensor_values(data, "trajectory", [steps, 10])
        np.testing.assert_array_equal(trajectory[-1], logits[digit])
        if panel_id == "digit_inspector":
            image = np.concatenate([tensor_values(data, slot, [392]) for slot in slots[-2:]])
            np.testing.assert_allclose(image, pixels, rtol=0, atol=1e-7)
            if target == 0 or finished_step is not None:
                last_batch = 0 if finished_step is None else min(target, finished_step - 1)
                for name in ("accuracy", "loss"):
                    curve = data["series"][name]
                    expected = np.arange(last_batch + 1)
                    np.testing.assert_array_equal(decode_values(curve["x"]), expected)
                    values = decode_values(curve["y"])
                    if values.size != len(expected) or not np.isfinite(values).all():
                        raise Fail(f"missing measured {name} at cursor {target}: {values}")
        frame_step = max(src["step"] for src in sources.values() if src["step"] is not None and src["step"] <= target)
        return probe_step, logits, trajectory, frame_step

    initial = s.call("panel_data", {"panel": "class_projection"})["data"]["cursor_info"]
    kept = initial["steps"]
    if finished_step is None:
        if len(kept) < 3 or kept[0] != first_step:
            raise Fail(f"expected kept cursor steps starting at {first_step}: {initial}")
    elif not kept or kept != list(range(first_step, finished_step + 1)):
        raise Fail(f"finished Class Separation must offer cursors {first_step} through {finished_step}: {initial}")

    def catalog_row(name, row, width):
        values = []
        for start in range(0, width, 64):
            count = [1, min(64, width - start)]
            sample = s.call("catalog_sample", {
                "id": f"{DIRECT_PROBE_PREFIX}{name}", "start": [row, start], "count": count,
            })["slice"]
            if sample["shape"] != count:
                raise Fail(f"the direct probe {name} gave an incomplete sample: {sample['shape']}")
            values.extend(np.asarray(sample["values"]).ravel())
        return values

    np.testing.assert_array_equal(catalog_row("labels", 0, 512), labels)
    np.testing.assert_allclose(catalog_row("images", digit, 784), pixels, rtol=0, atol=1e-7)
    latest_logits = catalog_row("logits", digit, 10)

    snapshots = {}
    with frame_log.open() as frames:
        header = frames.readline().rstrip("\n").split("\t")
        if header[0] != "frame" or "page" not in header or "sources" not in header:
            raise Fail(f"unexpected native frame log header: {header}")
        page_column = header.index("page")
        sources_column = header.index("sources")

        def complete_native_frame(target, expected_steps):
            while True:
                offset = frames.tell()
                line = frames.readline()
                if not line.endswith("\n"):
                    frames.seek(offset)
                    return False
                if line.startswith("# the log stops after"):
                    raise Fail(f"the native frame log ended before it recorded cursor {target}")
                if offset < frame_start:
                    continue
                fields = line.rstrip("\n").split("\t")
                if len(fields) != len(header) or not fields[0].isdecimal():
                    raise Fail(f"invalid complete native frame record while checking cursor {target}")
                if fields[page_column] != "blueprint":
                    continue
                try:
                    panels = json.loads(fields[sources_column])
                except json.JSONDecodeError as error:
                    raise Fail(f"invalid source diagnostics in native frame {fields[0]}: {error}") from error
                if not isinstance(panels, dict):
                    raise Fail(f"native frame {fields[0]} has no panel diagnostics")
                if all(panel in panels and panels[panel]["cursor_step"] == target and
                       not panels[panel]["cursor_live"] and
                       not any(panels[panel][flag] for flag in ("loading", "empty", "partial", "held"))
                       for panel in expected_steps):
                    for panel, expected in expected_steps.items():
                        if panels[panel]["error_card"] or panels[panel]["shown_step"] != expected:
                            raise Fail(f"wrong {panel} frame at cursor {target}: {panels[panel]}")
                    return True

        for target in (*kept, *reversed(kept[:-1])):
            cursor = s.call("cursor_set", {"step": target})["cursor"]
            if cursor["step"] != target or cursor["live"] or cursor["playing"]:
                raise Fail(f"cursor did not stay at step {target}: {cursor}")
            probe_step, logits, trajectory, frame_step = probe_frame("class_projection", target)
            detail_step, detail_logits, detail_trajectory, detail_frame_step = probe_frame("digit_inspector", target)
            if detail_step != probe_step:
                raise Fail(f"panels disagree on the probe at cursor {target}: {probe_step}, {detail_step}")
            np.testing.assert_array_equal(detail_logits, logits)
            np.testing.assert_array_equal(detail_trajectory, trajectory)
            if target == 0:
                np.testing.assert_allclose(logits, untrained, rtol=0, atol=1e-5)
            if target == kept[-1]:
                np.testing.assert_array_equal(logits[digit], latest_logits)
                if np.array_equal(logits, untrained):
                    raise Fail("the final retained logits equal the untrained probe")
            if target in snapshots:
                old_step, old_logits, old_trajectory = snapshots[target]
                if probe_step != old_step:
                    raise Fail(f"probe changed on return to cursor {target}: {old_step} to {probe_step}")
                np.testing.assert_array_equal(logits, old_logits)
                np.testing.assert_array_equal(trajectory, old_trajectory)
            else:
                snapshots[target] = probe_step, logits, trajectory
            expected_frames = {"class_projection": frame_step, "digit_inspector": detail_frame_step}
            # Read the bounded frame log without waiting for another agent event at each cursor.
            deadline = time.monotonic() + 3.0
            while not complete_native_frame(target, expected_frames):
                if time.monotonic() >= deadline:
                    raise Fail(f"both native panels failed to draw the probe at cursor {target}")
                time.sleep(0.02)
    return kept


def drive(args) -> dict:
    app_exe = args.app or find_built("caliper")
    mcp_exe = args.mcp or find_built("caliper-mcp")
    for label, exe in (("caliper", app_exe), ("caliper-mcp", mcp_exe)):
        if not exe or not Path(exe).is_file():
            raise Skip(f"{label} binary is not built")

    for rel in (
        "demo.toml",
        "mnist.py",
        "instruments/class_separation/class_separation.caliper.toml",
        "instruments/class_separation/class_separation.blueprint.toml",
    ):
        if not (EXAMPLE_DIR / rel).is_file():
            raise Fail(f"missing MNIST demo workspace file: {EXAMPLE_DIR / rel}")
    if not (EXAMPLE_DIR / "pieces").is_dir():
        raise Fail(f"missing MNIST demo pieces directory under {EXAMPLE_DIR}")

    env = {
        k: v for k, v in os.environ.items()
        if k not in (CALIPER_API, CALIPER_AUTOLAUNCH, CALIPER_EXIT_AFTER, CALIPER_INSTRUMENT_PATH)
        and not k.startswith("CALIPER_RUN_")
    }
    env["PYTHONPATH"] = str(ROOT / "python") + os.pathsep + env.get("PYTHONPATH", "")

    pre = subprocess.run(
        [args.python, "-c", "import numpy, torch, torchvision, caliper, caliper._netio, caliper._producer"],
        env=env, capture_output=True, text=True,
    )
    if pre.returncode != 0:
        raise Skip(f"Python runtime module missing: {pre.stderr.strip()[:300]}")

    if sys.platform == "darwin":
        gpu = subprocess.run(
            [args.python, "-c", "import torch; raise SystemExit(0 if torch.backends.mps.is_available() else 3)"],
            env=env, capture_output=True, text=True,
        )
        if gpu.returncode != 0:
            raise Skip("this machine has no Metal device")

    data_dir = Path(args.data_dir).expanduser().resolve()
    if not (data_dir / "MNIST" / "raw").exists():
        raise Skip(f"cached MNIST dataset not found under {data_dir}")

    work = Path(args.work).resolve()
    if work.exists():
        shutil.rmtree(work)
    (work / "data").mkdir(parents=True)
    (work / "user").mkdir()
    ws = work / "workspace"
    ws.mkdir()
    capture_dir = Path(args.capture_dir).resolve()
    capture_dir.mkdir(parents=True, exist_ok=True)

    # Copy examples/mnist/ workspace files (demo.toml, mnist.py, instruments/, pieces/).
    shutil.copy2(EXAMPLE_DIR / "demo.toml", ws / "demo.toml")
    shutil.copy2(EXAMPLE_DIR / "mnist.py", ws / "mnist.py")
    shutil.copytree(EXAMPLE_DIR / "instruments", ws / "instruments")
    shutil.copytree(EXAMPLE_DIR / "pieces", ws / "pieces")

    approvals = work / "approvals.txt"
    approvals.write_text("", encoding="utf-8")
    app_log = work / "app.log"
    frame_log = work / "frames.tsv"

    app_env = dict(env)
    app_env.update({
        CALIPER_AGENT_OFFLINE: "1",
        CALIPER_HIDDEN: "1",
        CALIPER_DATA_DIR: str(work / "data"),
        CALIPER_FRAME_LOG: str(frame_log),
        CALIPER_USER_INSTRUMENTS_DIR: str(work / "user"),
        CALIPER_WINDOW_SIZE: "1440x900",
        CALIPER_WORKSPACE: str(ws),
        CALIPER_RUN_PYTHON: args.python,
        CALIPER_MNIST_DATA_DIR: str(data_dir),
        CALIPER_TEST_APPROVALS: str(approvals),
        CALIPER_TEST_BLUEPRINT_UI: (
            f"patience event; setup dismiss; wait-file {work / 'switch-tab'}; page blueprint; click tab:digit_occlusion; "
            f"save dont-save; tab digit_occlusion; leave; touch {work / 'tab-open'}; "
            f"wait-file {work / 'scan-complete'}; click ui:probe_stage:Probe_Digit 0.35 0.5; leave; "
            f"wait-file {work / 'switch'}; click page:home; page landing; setup dismiss; "
            f"click section:demos; click demo:mnist; click demo-launch:mnist; page blueprint; touch {work / 'switched'}"
        ),
    })

    procs: list[subprocess.Popen] = []
    mcp: McpClient | None = None
    pids: set[int] = set()
    transcript = open(work / "transcript.jsonl", "w", encoding="utf-8")
    ui_events: Queue[str | None] = Queue()
    log_reader = None
    try:
        app = subprocess.Popen(
            [app_exe, "--hidden", "--api", "--api-port", "0"],
            env=app_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        procs.append(app)
        log_reader = Thread(target=record_app_log, args=(app, app_log, ui_events), daemon=True)
        log_reader.start()

        api_file = work / "data" / "api.json"
        deadline = time.monotonic() + 90.0
        while not api_file.exists():
            if app.poll() is not None:
                log_reader.join()
                log_txt = app_log.read_text(errors="replace")
                if "no Metal device" in log_txt or "renderer could not start" in log_txt:
                    raise Skip("this machine has no Metal device")
                raise Fail(f"caliper exited early ({app.returncode}):\n{log_txt[-1200:]}")
            if time.monotonic() > deadline:
                raise Fail("caliper wrote no api.json within 90 s")
            time.sleep(0.05)

        mcp = McpClient([mcp_exe, "--api-file", str(api_file)], env)
        procs.append(mcp.p)
        mcp.request("server/discover", {})
        s = AgentSession(mcp, approvals, transcript)

        # 1. Open Class Separation before the run starts so step zero enters its shipped history.
        opened = s.call("instrument_open", {"id": "class_separation"})
        if opened.get("id") != "class_separation":
            raise Fail(f"unexpected opened instrument: {opened}")

        # 2. Launch the canonical MNIST run in app mode until the shipped history has probe data.
        # Stop through run_stop below. A fixed step limit can end before eight snapshots arrive.
        started = s.call("run_start", {
            "script": "mnist.py",
            "args": [
                "--mode", "app",
                "--lr", "0.1",
                "--probe-every", "2",
                "--seed", "1",
                "--pace", "0.025",
                "--data-dir", str(data_dir),
            ],
        })
        run_id = started["run"]["id"]
        pids.update(pids_of(ws / "mnist.py"))
        s.until(
            "MNIST run attached",
            lambda: (lambda r: r and r["state"] in ("running", "exited") and (r.get("attached") or r["state"] == "exited"))(
                s.runs().get(run_id)
            ),
            90.0,
        )
        pids.update(pids_of(ws / "mnist.py"))

        # Wait until StepHistory accumulates multiple kept probe_logits steps (and latest >= 40 or run exits).
        def probe_history(cg: dict) -> tuple[dict, int]:
            cur = cg.get("cursor") or {}
            srcs = cg.get("sources") or []
            p_steps = 0
            for src in srcs:
                if src.get("id") == "probe_logits":
                    p_steps = int(src.get("steps") or 0)
            if p_steps == 0 and srcs:
                p_steps = max(int(src.get("steps") or 0) for src in srcs)
            return cur, p_steps

        def panels_ready_now() -> bool:
            for pid in ("class_projection", "digit_inspector"):
                pd = s.call("panel_data", {"panel": pid}, allow_error=True)
                uip = ((pd.get("data") or {}).get("ui_piece")) if not pd.get("isError") else None
                if not isinstance(uip, dict) or uip.get("state") != "ready" or uip.get("error") is not None:
                    return False
            return True

        def history_populated():
            cg = s.call("cursor_get", {})
            cur, p_steps = probe_history(cg)
            rstate = (s.runs().get(run_id) or {}).get("state")
            latest = int(cur.get("latest") or 0)
            if p_steps >= HISTORY_STEPS and latest >= 40 and panels_ready_now():
                return (cur, p_steps)
            if rstate in ("exited", "stopped") and p_steps >= HISTORY_STEPS and panels_ready_now():
                return (cur, p_steps)
            return None

        cur_before, initial_kept_steps = s.until("probe_logits populates StepHistory", history_populated, 90.0)

        # Pause the run cleanly if still running so scrubbing inspects steady historical steps.
        if s.runs().get(run_id, {}).get("state") == "running":
            s.call("run_pause", {"op": "pause", "run": run_id})
            s.until(
                "MNIST run paused",
                lambda: s.runs().get(run_id, {}).get("state") in ("paused", "exited"),
                45.0,
            )

        check_ui_data(s, {"class_projection": ("logits", "labels"),
                          "digit_inspector": ("logits", "labels", "image_top", "image_bot")}, Fail)
        live_catalog = {
            entry["id"]: entry for entry in s.call("catalog_list", {"kind": "live"})["entries"]
        }
        for source, shape in {
            f"{DIRECT_PROBE_PREFIX}logits": [512, 10],
            f"{DIRECT_PROBE_PREFIX}labels": [1, 512],
            f"{DIRECT_PROBE_PREFIX}images": [512, 784],
        }.items():
            if live_catalog.get(source, {}).get("shape") != shape:
                raise Fail(f"expected {source} with shape {shape}, got {live_catalog.get(source)}")
        scrubbed = check_probe_history(s, data_dir, frame_log)
        s.call("cursor_set", {"live": True})
        s.call("source_patch", {"id": "probe_logits", "patch": {"history": HISTORY_STEPS}})
        history_result = check_kept_steps(s, "probe_logits", Fail)
        cg_paused = s.call("cursor_get", {})
        cur_paused, paused_kept_steps = probe_history(cg_paused)
        first_step = int(cur_paused.get("first") or 0)
        latest_step = int(cur_paused.get("latest") or 0)
        if paused_kept_steps < 3 or latest_step <= first_step:
            raise Fail(f"expected >= 3 kept steps in StepHistory, got: {cg_paused}")

        # 3. Verify both UI pieces report state == "ready" and error == null.
        for pid in ("class_projection", "digit_inspector"):
            check_ui_panel_ready(s, pid)

        # 5. Select digit 259 via state.set and verify both panels observe it with zero errors.
        s.call("state_set", {"id": "selected_digit", "value": 63})
        s.pace(0.2)
        s.call("state_set", {"id": "selected_digit", "value": 259})
        s.pace(0.35)
        st_map = {
            st["id"]: st.get("value")
            for st in (s.call("state_get", {"ids": ["selected_digit", "projection_space"]}).get("states") or [])
        }
        if st_map.get("selected_digit") != 259:
            raise Fail(f"expected selected_digit == 259, got: {st_map}")
        if st_map.get("projection_space") != "probs":
            raise Fail(f"expected default projection_space == 'probs', got: {st_map}")
        for pid in ("class_projection", "digit_inspector"):
            check_ui_panel_ready(s, pid, expected_digit=259)

        # 6. Verify review.status, program.status, and zero UI-piece / foreign approval cards.
        rev = s.call("review_status", {})
        if (
            not isinstance(rev, dict)
            or rev.get("origin") != "mcp"
            or rev.get("blueprint_edits") is not True
            or rev.get("destructive") is not True
            or rev.get("pending", 0) != 0
            or set(rev.keys()) != {"origin", "blueprint_edits", "destructive"}
        ):
            raise Fail(f"unexpected review.status response: {rev}")
        prog_st = s.call("program_status", {})
        programs = prog_st.get("programs")
        expected_programs = {("class_axes_ui", "piece"), ("digit_inspector_ui", "piece")}
        if (not isinstance(programs, list) or len(programs) != len(expected_programs)
                or {(p.get("id"), p.get("kind")) for p in programs} != expected_programs):
            raise Fail(f"unexpected program.status response: {prog_st}")
        for prog in programs:
            pstate = prog.get("state")
            dstate = (prog.get("draw") or {}).get("state")
            err = prog.get("error") or {}
            if pstate == "review" or dstate == "review" or err.get("code") == "program.needs_review":
                raise Fail(f"program requires foreign review: {prog}")
            if pstate == "refused" or prog.get("error") is not None:
                raise Fail(f"UI program failed: {prog}")

        # 7. Capture frame via MCP and verify non-blank RGBA PNG pixels.
        cap_raw = s.call_raw("capture_frame", {})
        cap_sc = cap_raw.get("structuredContent") or {}
        png_b64 = cap_sc.get("png_base64") or ""
        if not png_b64:
            for item in cap_raw.get("content") or []:
                if isinstance(item, dict) and item.get("type") == "image" and item.get("data"):
                    png_b64 = str(item["data"])
                    break
        if not png_b64:
            raise Fail(f"capture_frame returned empty image payload: {cap_sc}")
        png_bytes = base64.b64decode(png_b64)
        w, h, ctype, distinct = inspect_png_rgba(png_bytes)
        if w < 1280 or h < 720 or distinct < 16:
            raise Fail(f"captured frame looks blank or undersized: {w}x{h}, ctype={ctype}, distinct={distinct}")
        shot_path = capture_dir / "class_separation_acceptance.png"
        shot_path.write_bytes(png_bytes)

        # Keep fewer probe snapshots than either metric to force an older
        # metric stamp outside the complete Class Separation range.
        s.call("source_patch", {"id": "probe_logits", "patch": {"history": 3}})
        retained = {source["id"]: source for source in s.call("cursor_get")["sources"]}
        probe = retained["probe_logits"]
        metrics = [retained[name] for name in ("accuracy", "loss")]
        if probe["steps"] != 3 or any(metric["first"] >= probe["first"] for metric in metrics):
            raise Fail(f"expected a probe history shorter than either metric: {retained}")
        held = s.call("cursor_set", {"step": 0})["cursor"]
        if held["step"] != probe["first"] or held["first"] != probe["first"] or held["live"] or held["playing"]:
            raise Fail(f"expected a held cursor at the first retained probe {probe['first']}, got {held}")
        reduced = check_probe_history(s, data_dir, frame_log, first_step=probe["first"])
        last = max(source["last"] for source in (probe, *metrics))
        if reduced != list(range(probe["first"], last + 1)):
            raise Fail(f"reduced Class Separation range differs from its retained sources: {reduced}, {retained}")

        # A cold tab must display both probe panels and evaluate its scan at the paused step.
        s.call("cursor_set", {"live": True})
        paused_step = s.run_step(run_id)
        (work / "switch-tab").touch()
        wait_for_ui(app, ui_events, "[ui] touch tab-open")
        # The marker confirms that the reader copied the preceding app output.
        log_txt = app_log.read_text(errors="replace")
        if "program.needs_review" in log_txt:
            raise Fail("unexpected foreign piece review card in app log")
        if "(agent) approved" in log_txt or "(agent) waiting" in log_txt:
            raise Fail("unexpected UI piece cmd.run approval card in app log")
        # The 6-by-6 cover has 23 positions on each axis of the 28-by-28 MNIST image.
        s.until("Digit Occlusion scan at the paused step", lambda:
                s.call("state_get", {"ids": ["completed"]})["states"][0]["value"] == 23 * 23)
        for panel in ("probe_stage", "probe_scores"):
            check_ui_panel_ready(s, panel)
        sources = s.call("panel_data", {"panel": "probe_stage"})["data"]["bound_sources"]
        stamps = {src["slot"]: src["step"] for src in sources if src["slot"] == "labels" or src["slot"].startswith("images_")}
        # The probe binds one label program and eight pages of MNIST images.
        expected = {name: paused_step for name in ["labels", *(f"images_{n}" for n in range(8))]}
        if stamps != expected:
            raise Fail(f"expected probe snapshots at paused step {paused_step}, got {stamps}")
        (work / "scan-complete").touch()
        s.until("visible probe slider responds to a click", lambda:
                s.call("state_get", {"ids": ["probe_digit"]})["states"][0]["value"] > 0)
        if s.runs()[run_id]["state"] != "paused" or s.run_step(run_id) != paused_step:
            raise Fail("the run advanced during the paused instrument switch")

        if s.runs().get(run_id, {}).get("state") in ("running", "paused"):
            s.call("run_stop", {"run": run_id})
            s.until(
                "MNIST run stopped",
                lambda: s.runs().get(run_id, {}).get("state") in ("stopped", "exited"),
                45.0,
            )

        # The ended stream still serves its last data until the workspace changes.
        before_switch = s.call("catalog_list", {"kind": "live"})["entries"]
        if not before_switch:
            raise Fail("the original workspace has no live catalog entries before the switch")
        s.call("instrument_open", {"id": "class_separation"})
        (work / "switch").touch()
        wait_for_ui(app, ui_events, "[ui] touch switched")
        wait_for_ui(app, ui_events, "[ui] done")
        # The built-in demo starts its own run in the new workspace, so its entries are expected there. Read them once
        # that run has published something, and fail on any entry of the old stream (the same live session). A check
        # that read the catalog before the new run published would see nothing and pass whatever the app did.
        def origin_of(entry):
            return entry.get("origin") or {}
        old_sessions = {origin_of(e).get("session") for e in before_switch} - {None}
        if not old_sessions:
            raise Fail("the old stream's live entries name no session, so a carried entry cannot be told")
        # The wait ends on the first live entry of the new run, with this script's own bound for a first publication.
        def new_stream():
            entries = s.call("catalog_list", {"kind": "live"})["entries"]
            sessions = {origin_of(e).get("session") for e in entries} - {None}
            return (entries, sessions) if sessions else None
        after, new_sessions = s.until("the new workspace's run published a live entry", new_stream, 90.0)
        carried = [e for e in after if origin_of(e).get("session") in old_sessions]
        if carried:
            raise Fail(f"the new workspace published the previous stream: {carried}")

        return {
            "run_id": run_id,
            "history": history_result,
            "initial_kept_steps": initial_kept_steps,
            "paused_kept_steps": paused_kept_steps,
            "first_step": first_step,
            "latest_step": latest_step,
            "scrubbed_steps": scrubbed,
            "reduced_scrubbed_steps": reduced,
            "selected_digit": st_map["selected_digit"],
            "projection_space": st_map["projection_space"],
            "review_status": rev,
            "program_states": {p["id"]: p["state"] for p in programs},
            "capture": {"path": str(shot_path), "width": w, "height": h, "color_type": ctype, "distinct": distinct},
        }
    finally:
        primary_exc = sys.exc_info()[0]
        try:
            pids.update(pids_of(ws / "mnist.py"))
        except Exception:
            pass
        transcript.close()
        if mcp is not None and mcp.p.stdin is not None:
            try:
                mcp.p.stdin.close()
            except Exception:
                pass
        for p in reversed(procs):
            try:
                stop_proc(p)
            except Exception:
                pass
        if mcp is not None:
            mcp.close()
        if log_reader is not None and app.poll() is not None:
            log_reader.join()
        try:
            pids.update(pids_of(ws / "mnist.py"))
        except Exception:
            pass
        deadline = time.monotonic() + 10.0
        while any(alive(pid) for pid in pids) and time.monotonic() < deadline:
            time.sleep(0.1)
        left = [pid for pid in pids if alive(pid)]
        for pid in left:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if left and primary_exc is None:
            raise Fail(f"MNIST child process survived shutdown: {left}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("capture_dir", nargs="?", default=str(ROOT / "build" / "class-separation-captures"))
    ap.add_argument("--app", default=os.environ.get("CALIPER_APP"))
    ap.add_argument("--mcp", default=os.environ.get("CALIPER_MCP"))
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--work", default=str(ROOT / "build" / "class-separation-work"))
    ap.add_argument("--ctest", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    try:
        summary = drive(args)
        elapsed = time.monotonic() - t0
        summary["elapsed_s"] = round(elapsed, 2)
    except Skip as exc:
        print(f"caliper_class_separation_acceptance skipped: {exc}", flush=True)
        return 1 if os.environ.get("CALIPER_REQUIRE_GPU") == "1" else (77 if args.ctest else 2)
    except Fail as exc:
        print(f"caliper_class_separation_acceptance FAILED: {exc}", file=sys.stderr, flush=True)
        return 1

    print(json.dumps(summary, indent=2), flush=True)
    print("caliper_class_separation_acceptance passed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
