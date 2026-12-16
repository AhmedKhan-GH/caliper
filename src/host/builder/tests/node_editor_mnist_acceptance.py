#!/usr/bin/env python3
"""End-to-end real-model MNIST acceptance test for the M19 Node Editor.

Drives the hidden Caliper App with CALIPER_NODE_EDITOR=1 over caliper-mcp and
CALIPER_TEST_BLUEPRINT_UI while a real PyTorch GPU (MPS on macOS, CUDA on
Linux) MNIST training run streams live tensors:

1. Copies examples/mnist/ into an isolated workspace, creates a writable user
   copy of class_separation, ensures the live loss_history window source is
   present, adds a live_curve series panel, and saves the copy.
2. Starts python/caliper/examples/mnist.py on the platform GPU (--probe-every 1
   --probe-size 512 --seed 1 --pace 0.02) and waits for live MNIST catalog
   views (loss, accuracy, probe.class_separation.{logits,labels,images},
   conv1.filters, fc1.weight.hist) and advancing steps (>= 3).
3. Enters Build -> Graph mode in the hidden app, verifies live Node Editor
   badges and pins are drawn, clicks the inline Trail checkbox, and drags the
   accuracy_history output pin to the live_curve y input. It captures the
   graph in live_mnist_wired.png.
4. Verifies via MCP while MNIST keeps advancing steps that live_curve hot-reloaded
   and streams live advancing points for both loss_history and accuracy_history,
   the projected trail appears and disappears at a held step, and both MNIST UI pieces stay ready.
5. Triggers Undo (Cmd+Z) and verifies live_curve reverts live, triggers Redo
   (Shift+Cmd+Z) and verifies accuracy_history returns live, triggers Save, and
   verifies the saved .blueprint.toml round-trips losslessly on disk.

Exits 77 under --ctest (or 2 standalone) when the platform GPU device
(Metal/MPS on macOS, CUDA on Linux), torch/torchvision, native modules
(_netio/_producer), or the cached MNIST dataset are unavailable, unless
CALIPER_REQUIRE_GPU=1.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import shutil
import signal
import struct
import subprocess
import sys
import time
import tomllib
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from caliper._env_gen import (  # noqa: E402
    CALIPER_AGENT_OFFLINE,
    CALIPER_API,
    CALIPER_AUTOLAUNCH,
    CALIPER_DATA_DIR,
    CALIPER_EXIT_AFTER,
    CALIPER_HIDDEN,
    CALIPER_INSTRUMENT_PATH,
    CALIPER_MNIST_DATA_DIR,
    CALIPER_NODE_EDITOR,
    CALIPER_RUN_PYTHON,
    CALIPER_TEST_APPROVALS,
    CALIPER_TEST_BLUEPRINT_UI,
    CALIPER_TEST_BLUEPRINT_UI_SHOTS,
    CALIPER_USER_INSTRUMENTS_DIR,
    CALIPER_WINDOW_SIZE,
    CALIPER_WORKSPACE,
)

EXAMPLE_DIR = ROOT / "examples" / "mnist"
DEFAULT_DATA_DIR = Path(
    os.environ.get(CALIPER_MNIST_DATA_DIR, str(Path.home() / ".cache" / "caliper" / "mnist"))
).expanduser()

PLACES = {"caliper": "caliper", "caliper-mcp": "src/builder/mcp/caliper-mcp"}
META = {
    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
    "io.modelcontextprotocol/clientCapabilities": {},
    "io.modelcontextprotocol/clientInfo": {"name": "node-editor-mnist-acceptance", "version": "1"},
}
MCP_CARDS = {
    "blueprint_new", "blueprint_open", "instrument_open", "instrument_copy", "instrument_save",
    "source_add", "source_patch", "panel_create", "panel_patch", "run_start", "run_pause",
    "run_stop", "state_set", "cursor_set",
}
REQUIRED_LIVE_VIEWS = (
    "live:loss",
    "live:accuracy",
    "live:probe.class_separation.logits",
    "live:probe.class_separation.labels",
    "live:probe.class_separation.images",
    "live:conv1.filters",
    "live:fc1.weight.hist",
)


class Skip(Exception):
    pass


class Fail(Exception):
    pass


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


def inspect_png(png_bytes: bytes) -> tuple[int, int, int, int]:
    if png_bytes[:8] != b"\x89PNG\r\n\x1a\n":
        raise Fail("screenshot is not a valid PNG")
    pos, idat, hdr = 8, [], None
    while pos < len(png_bytes):
        n, tag = struct.unpack(">I4s", png_bytes[pos:pos + 8])
        if tag == b"IHDR":
            hdr = struct.unpack(">IIBBBBB", png_bytes[pos + 8:pos + 21])
        elif tag == b"IDAT":
            idat.append(png_bytes[pos + 8:pos + 8 + n])
        pos += 12 + n
    if hdr is None:
        raise Fail("screenshot lacks IHDR")
    w, h, depth, ctype, _, _, interlace = hdr
    if depth != 8 or ctype not in (2, 6) or interlace:
        raise Fail(f"unsupported PNG header: {hdr}")
    bpp = 3 if ctype == 2 else 4
    stride = w * bpp
    raw = zlib.decompress(b"".join(idat))
    if len(raw) != h * (stride + 1):
        raise Fail(f"unexpected decompressed PNG size: {len(raw)} vs {h * (stride + 1)}")
    pixels = _unfilter_png_scanlines(raw, w, h, bpp)
    total_px = w * h
    step_px = max(1, total_px // 16384)
    distinct = {pixels[i:i + 3] for i in range(0, total_px * bpp, step_px * bpp)}
    return w, h, ctype, len(distinct)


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
        for stream in (self.p.stdin, self.p.stdout):
            if stream is not None:
                try:
                    stream.close()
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
                raise Skip("build has no WGSL compiler library")
            raise Fail(f"{tool} failed: {json.dumps(r)[:900]}")
        return r

    def call(self, tool: str, args: dict | None = None, *, allow_error: bool = False) -> dict:
        r = self.call_raw(tool, args, allow_error=allow_error)
        return r.get("structuredContent", {}) if not r.get("isError") else r

    def pace(self, seconds: float = 0.25) -> None:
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
            self.pace(0.25)

    def runs(self) -> dict[str, dict]:
        return {r["id"]: r for r in self.call("run_list", {}).get("runs", [])}


def panel_y_bindings(bp_toml: str, panel_id: str) -> list[str]:
    doc = tomllib.loads(bp_toml)
    for p in doc.get("panel", []):
        if p.get("id") == panel_id:
            y = (p.get("bind") or {}).get("y")
            if isinstance(y, list):
                return list(y)
            if isinstance(y, str):
                return [y]
            return []
    raise Fail(f"panel {panel_id} not found in blueprint")


def check_ui_panel_ready(s: AgentSession, panel_id: str) -> None:
    pd = s.call("panel_data", {"panel": panel_id})
    data = pd.get("data") or {}
    uip = data.get("ui_piece")
    if not isinstance(uip, dict) or uip.get("state") != "ready" or uip.get("error") is not None:
        raise Fail(f"panel {panel_id} not ready: {json.dumps(pd)[:500]}")


def projection_plot(s: AgentSession) -> bytes:
    from PIL import Image

    result = s.call_raw("panel_render", {"id": "class_projection", "width": 960, "height": 600})
    image = next((item["data"] for item in result.get("content", []) if item["type"] == "image"), None)
    if image is None:
        raise Fail("Class-Axis Projection render did not return an image")
    with Image.open(io.BytesIO(base64.b64decode(image))) as frame:
        # Exclude the checkbox and controls above the plot.
        return frame.crop((0, frame.height // 3, frame.width, frame.height)).convert("RGB").tobytes()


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
            raise Skip("this machine has no Metal/MPS device")
        device = "mps"
    else:
        gpu = subprocess.run(
            [args.python, "-c", "import torch; raise SystemExit(0 if torch.cuda.is_available() else 3)"],
            env=env, capture_output=True, text=True,
        )
        if gpu.returncode != 0:
            raise Skip("this machine has no CUDA device")
        device = "cuda"

    data_dir = Path(args.data_dir).expanduser().resolve()
    if not (data_dir / "MNIST" / "raw").exists():
        raise Skip(f"cached MNIST dataset not found under {data_dir}")

    work = Path(args.work).resolve()
    if work.exists():
        shutil.rmtree(work)
    work_created = False
    ws = work / "workspace"
    procs: list[subprocess.Popen] = []
    mcp: McpClient | None = None
    pids: set[int] = set()
    run_id: str | None = None
    transcript = None
    alog_fh = None
    try:
        (work / "data").mkdir(parents=True)
        work_created = True
        (work / "user").mkdir()
        shots_dir = work / "shots"
        shots_dir.mkdir()
        ws.mkdir()
        capture_dir = Path(args.capture_dir).resolve()
        capture_dir.mkdir(parents=True, exist_ok=True)

        shutil.copy2(EXAMPLE_DIR / "demo.toml", ws / "demo.toml")
        shutil.copy2(EXAMPLE_DIR / "mnist.py", ws / "mnist.py")
        shutil.copytree(EXAMPLE_DIR / "instruments", ws / "instruments")
        shutil.copytree(EXAMPLE_DIR / "pieces", ws / "pieces")

        approvals = work / "approvals.txt"
        approvals.write_text("", encoding="utf-8")
        app_log = work / "app.log"

        gate_enter_graph = work / "gate-enter-graph"
        gate_connect = work / "gate-connect"
        gate_wired_done = work / "gate-wired-done"
        gate_clear_trail = work / "gate-clear-trail"
        gate_undo = work / "gate-undo"
        gate_undone = work / "gate-undone"
        gate_redo = work / "gate-redo"
        gate_saved = work / "gate-saved"
        gate_quit = work / "gate-quit"

        ui_script = "; ".join([
            "setup dismiss",
            f"patience {args.limit_s:g}",
            f"wait-file {gate_enter_graph}",
            "page blueprint",
            "click bar:build",
            "click bar:graph",
            "item graph:live:status present",
            "item graph:node:catalog:live:loss present",
            "item graph:pin:source:accuracy_history:out present",
            "item graph:pin:panel:live_curve:y present",
            "item graph:live:state:show_trail:toggle present",
            "click graph:live:state:show_trail:toggle",
            f"wait-file {gate_connect}",
            "drag graph:pin:source:accuracy_history:out to graph:pin:panel:live_curve:y steps 10",
            "leave",
            "wait 3",
            "shot live_mnist_wired",
            f"touch {gate_wired_done}",
            f"wait-file {gate_clear_trail}",
            "click graph:live:state:show_trail:toggle",
            f"wait-file {gate_undo}",
            "key cmd+z",
            "wait 2",
            f"touch {gate_undone}",
            f"wait-file {gate_redo}",
            "key cmd+shift+z",
            "wait 2",
            "click bar:save",
            "wait 3",
            f"touch {gate_saved}",
            f"wait-file {gate_quit}",
            "quit",
        ])

        app_env = dict(env)
        app_env.update({
            CALIPER_NODE_EDITOR: "1",
            CALIPER_AGENT_OFFLINE: "1",
            CALIPER_HIDDEN: "1",
            CALIPER_DATA_DIR: str(work / "data"),
            CALIPER_USER_INSTRUMENTS_DIR: str(work / "user"),
            # Keep the detached Trail node below the live sources in view.
            CALIPER_WINDOW_SIZE: "1600x1600",
            CALIPER_WORKSPACE: str(ws),
            CALIPER_RUN_PYTHON: args.python,
            CALIPER_MNIST_DATA_DIR: str(data_dir),
            CALIPER_TEST_APPROVALS: str(approvals),
            CALIPER_TEST_BLUEPRINT_UI: ui_script,
            CALIPER_TEST_BLUEPRINT_UI_SHOTS: str(shots_dir),
        })

        transcript = open(work / "transcript.jsonl", "w", encoding="utf-8")
        alog_fh = open(app_log, "w", encoding="utf-8")
        app = subprocess.Popen(
            [app_exe, "--hidden", "--api", "--api-port", "0"],
            env=app_env, stdout=alog_fh, stderr=subprocess.STDOUT, text=True,
        )
        procs.append(app)

        api_file = work / "data" / "api.json"
        deadline = time.monotonic() + 90.0
        while not api_file.exists():
            if app.poll() is not None:
                alog_fh.flush()
                log_txt = app_log.read_text(errors="replace")
                if "no Metal device" in log_txt or "renderer could not start" in log_txt:
                    raise Skip("this machine has no usable GPU renderer")
                raise Fail(f"caliper exited early ({app.returncode}):\n{log_txt[-1500:]}")
            if time.monotonic() > deadline:
                raise Fail("caliper wrote no api.json within 90 s")
            time.sleep(0.05)

        mcp = McpClient([mcp_exe, "--api-file", str(api_file)], env)
        procs.append(mcp.p)
        mcp.request("server/discover", {})
        s = AgentSession(mcp, approvals, transcript)

        # 1. Create and open a writable saved user copy of class_separation with a live series panel.
        copy_id = "class_sep_node_editor"
        s.call("instrument_copy", {"from": "class_separation", "id": copy_id})
        opened = s.call("instrument_open", {"id": copy_id})
        if opened.get("id") != copy_id:
            raise Fail(f"unexpected opened copy id: {opened}")
        existing_sources = {
            src.get("id")
            for src in tomllib.loads(s.call("blueprint_get", {}).get("text", "")).get("source", [])
        }
        if "loss_history" not in existing_sources:
            s.call("source_add", {
                "id": "loss_history",
                "from": "loss",
                "transform": [{"op": "window"}],
            })
        s.call("panel_create", {
            "id": "live_curve",
            "primitive": "series",
            "title": "Live Training Curve",
            "bind": {"y": "loss_history"},
        })
        s.call("instrument_save", {"overwrite": True})

        # 2. Start real live PyTorch GPU run of mnist.py and wait for all live views and steps >= 3.
        started = s.call("run_start", {
            "script": "mnist.py",
            "args": [
                "--mode", "app",
                "--device", device,
                "--probe-every", "1",
                "--probe-size", "512",
                "--seed", "1",
                "--pace", "0.02",
                "--data-dir", str(data_dir),
            ],
        })
        run_id = started["run"]["id"]
        pids.update(pids_of(ws / "mnist.py"))
        s.until(
            f"MNIST {device.upper()} run attached",
            lambda: (lambda r: r and r["state"] == "running" and r.get("attached"))(s.runs().get(run_id)),
            90.0,
        )
        pids.update(pids_of(ws / "mnist.py"))

        def live_streams_and_steps_ready():
            entries = {e["id"]: e for e in s.call("catalog_list", {"kind": "live", "limit": 200}).get("entries", [])}
            if not all(v in entries for v in REQUIRED_LIVE_VIEWS):
                return None
            cg = s.call("cursor_get", {})
            latest = int((cg.get("cursor") or {}).get("latest") or 0)
            if latest < 3:
                return None
            pd = s.call("panel_data", {"panel": "live_curve"}, allow_error=True)
            lines = ((pd.get("data") or {}).get("lines") or []) if not pd.get("isError") else []
            if not lines or int(lines[0].get("count") or 0) < 3:
                return None
            return latest

        initial_step = s.until("live MNIST views and steps >= 3", live_streams_and_steps_ready, 120.0)

        def trail_enabled():
            states = s.call("state_get", {"ids": ["show_trail"]}).get("states", [])
            return next((st.get("value") for st in states if st["id"] == "show_trail"), None)

        # 3. Enable Trail in the live graph before rewiring the curve.
        if trail_enabled() is not False:
            raise Fail("Trail must start off")
        s.call("cursor_set", {"step": initial_step})
        check_ui_panel_ready(s, "class_projection")
        plot_without_trail = projection_plot(s)
        gate_enter_graph.touch()
        s.until("inline Trail is on", lambda: trail_enabled() is True, 30.0)
        if projection_plot(s) == plot_without_trail:
            raise Fail("Enabling Trail did not change the projection plot")
        gate_connect.touch()
        s.until("Node Editor live pin drag, inline state click, and capture finished",
                lambda: gate_wired_done.exists() or app.poll() is not None,
                args.limit_s)
        if not gate_wired_done.exists():
            alog_fh.flush()
            raise Fail(f"caliper exited during Node Editor drag/click:\n{app_log.read_text(errors='replace')[-2000:]}")

        # Verify blueprint_get shows the newly wired accuracy_history!
        bp_wired = s.call("blueprint_get", {}).get("text", "")
        y_wired = panel_y_bindings(bp_wired, "live_curve")
        if y_wired != ["loss_history", "accuracy_history"]:
            raise Fail(f"expected live_curve.bind.y == ['loss_history', 'accuracy_history'], got: {y_wired}")

        if trail_enabled() is not True:
            raise Fail("Class Separation lost the Trail state after rewiring")
        gate_clear_trail.touch()
        s.until("inline Trail is off", lambda: trail_enabled() is False, 30.0)
        if projection_plot(s) != plot_without_trail:
            raise Fail("Disabling Trail did not restore the projection plot")
        s.call("cursor_set", {"live": True})

        # Verify live MNIST run stays responsive and advances >= 2 more steps after rewiring!
        step_after_wire = int((s.call("cursor_get", {}).get("cursor") or {}).get("latest") or 0)

        def advancing_dual_lines():
            pd = s.call("panel_data", {"panel": "live_curve"})
            if pd.get("error") is not None:
                return None
            lines = (pd.get("data") or {}).get("lines") or []
            by_bind = {ln.get("binding"): ln for ln in lines}
            if set(by_bind.keys()) != {"loss_history", "accuracy_history"}:
                return None
            acc_ln = by_bind["accuracy_history"]
            loss_ln = by_bind["loss_history"]
            if int(acc_ln.get("count") or 0) < step_after_wire + 2:
                return None
            if acc_ln.get("last") is None or loss_ln.get("last") is None:
                return None
            return by_bind

        wired_lines = s.until("live_curve hot-reloaded and advances both MNIST streams", advancing_dual_lines, 90.0)
        check_ui_panel_ready(s, "class_projection")
        check_ui_panel_ready(s, "digit_inspector")

        # 4. Trigger Undo (Cmd+Z) and verify the wire reverts live!
        gate_undo.touch()
        s.until("Node Editor Undo completed", lambda: gate_undone.exists() or app.poll() is not None, 60.0)
        if not gate_undone.exists():
            alog_fh.flush()
            raise Fail(f"caliper exited during Undo:\n{app_log.read_text(errors='replace')[-2000:]}")
        y_undone = panel_y_bindings(s.call("blueprint_get", {}).get("text", ""), "live_curve")
        if y_undone != ["loss_history"]:
            raise Fail(f"expected Undo to revert live_curve.bind.y to ['loss_history'], got: {y_undone}")
        s.until(
            "panel_data reflects reverted single loss_history stream",
            lambda: [
                ln.get("binding")
                for ln in ((s.call("panel_data", {"panel": "live_curve"}).get("data") or {}).get("lines") or [])
            ] == ["loss_history"],
            30.0,
        )

        # 5. Trigger Redo (Shift+Cmd+Z) and Save (click bar:save), then verify lossless disk round-trip!
        gate_redo.touch()
        s.until("Node Editor Redo and Save completed", lambda: gate_saved.exists() or app.poll() is not None, 60.0)
        if not gate_saved.exists():
            alog_fh.flush()
            raise Fail(f"caliper exited during Redo/Save:\n{app_log.read_text(errors='replace')[-2000:]}")
        y_redone = panel_y_bindings(s.call("blueprint_get", {}).get("text", ""), "live_curve")
        if y_redone != ["loss_history", "accuracy_history"]:
            raise Fail(f"expected Redo to restore accuracy_history wire, got: {y_redone}")

        saved_bp_path = ws / "instruments" / copy_id / f"{copy_id}.blueprint.toml"

        def saved_on_disk():
            if not saved_bp_path.is_file():
                return None
            txt = saved_bp_path.read_text(encoding="utf-8")
            try:
                y = panel_y_bindings(txt, "live_curve")
            except Exception:
                return None
            return txt if y == ["loss_history", "accuracy_history"] else None

        disk_toml = s.until("saved .blueprint.toml written to disk with rewired live_curve", saved_on_disk, 30.0)
        parsed = tomllib.loads(disk_toml)
        if parsed.get("caliper_blueprint") != 4:
            raise Fail(f"unexpected blueprint version on disk: {parsed.get('caliper_blueprint')}")
        if not isinstance(parsed.get("instrument"), dict) or not isinstance(parsed.get("layout"), dict):
            raise Fail("saved blueprint missing [instrument] or [layout]")
        prog_ids = {p.get("id") for p in parsed.get("program", [])}
        state_ids = {st.get("id") for st in parsed.get("state", [])}
        ctrl_ids = {c.get("id") for c in parsed.get("control", [])}
        if not {"class_axes_ui", "digit_inspector_ui"}.issubset(prog_ids):
            raise Fail(f"saved blueprint lost original [[program]] entries: {prog_ids}")
        if not {"selected_digit", "show_trail", "projection_space"}.issubset(state_ids):
            raise Fail(f"saved blueprint lost original [[state]] entries: {state_ids}")
        if not {"step_transport", "run_pause_btn"}.issubset(ctrl_ids):
            raise Fail(f"saved blueprint lost original [[control]] entries: {ctrl_ids}")
        val_res = s.call("blueprint_validate", {"text": disk_toml})
        if not val_res.get("ok", True) or any(d.get("severity") == "error" for d in val_res.get("diagnostics", [])):
            raise Fail(f"saved .blueprint.toml failed validation: {val_res}")

        # 6. Verify captured offscreen Metal PNG screenshot and copy to capture_dir.
        shot_src = shots_dir / "live_mnist_wired.png"
        if not shot_src.is_file():
            raise Fail(f"missing live_mnist_wired.png under {shots_dir}")
        png_bytes = shot_src.read_bytes()
        w, h, ctype, distinct = inspect_png(png_bytes)
        if w < 1280 or h < 720 or distinct < 32:
            raise Fail(f"live_mnist_wired.png looks blank or undersized: {w}x{h} ctype={ctype} distinct={distinct}")
        shot_dst = capture_dir / "live_mnist_wired.png"
        shutil.copy2(shot_src, shot_dst)

        # 7. Stop MNIST cleanly and exit app.
        if run_id is not None:
            s.call("run_stop", {"run": run_id}, allow_error=True)
            s.until(
                "MNIST run stopped",
                lambda: (s.runs().get(run_id) or {}).get("state") in ("stopped", "exited", None),
                30.0,
            )
            run_id = None

        gate_quit.touch()
        app.wait(timeout=30)
        alog_fh.flush()
        log_txt = app_log.read_text(errors="replace")
        if "[imgui-error]" in log_txt:
            raise Fail("app log reported Dear ImGui error during live Node Editor session")
        if app.returncode != 0:
            raise Fail(f"caliper exited with status {app.returncode}:\n{log_txt[-1500:]}")

        return {
            "initial_step": initial_step,
            "step_after_wire": step_after_wire,
            "accuracy_points": wired_lines["accuracy_history"]["count"],
            "loss_points": wired_lines["loss_history"]["count"],
            "trail_rendered": True,
            "screenshot": str(shot_dst),
            "screenshot_size": [w, h],
            "distinct_colors": distinct,
        }
    finally:
        primary_exc = sys.exc_info()[0]
        try:
            pids.update(pids_of(ws / "mnist.py"))
        except Exception:
            pass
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
            try:
                mcp.close()
            except Exception:
                pass
        if transcript is not None:
            try:
                transcript.close()
            except Exception:
                pass
        if alog_fh is not None:
            try:
                alog_fh.close()
            except Exception:
                pass
        try:
            pids.update(pids_of(ws / "mnist.py"))
        except Exception:
            pass
        for pid in list(pids):
            if alive(pid):
                try:
                    os.kill(pid, signal.SIGTERM)
                except OSError:
                    pass
        deadline = time.monotonic() + 10.0
        while any(alive(pid) for pid in pids) and time.monotonic() < deadline:
            time.sleep(0.05)
        left = [pid for pid in pids if alive(pid)]
        for pid in left:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        if left:
            kill_deadline = time.monotonic() + 3.0
            while any(alive(pid) for pid in left) and time.monotonic() < kill_deadline:
                time.sleep(0.05)
        survivors = [pid for pid in pids if alive(pid)]
        if work_created and not args.keep_work and work.exists():
            try:
                shutil.rmtree(work)
            except Exception:
                pass
        if (left or survivors) and primary_exc is None:
            raise Fail(f"MNIST child process survived shutdown: {survivors or left}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture_dir", nargs="?", default=str(ROOT / "build" / "node-editor-mnist-captures"))
    parser.add_argument("--app", default=None)
    parser.add_argument("--mcp", default=None)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--work", default=str(ROOT / "build" / "node-editor-mnist-work"))
    parser.add_argument("--keep-work", action="store_true", help="keep temporary work directory after the run")
    parser.add_argument("--limit-s", type=float, default=240.0)
    parser.add_argument("--ctest", action="store_true")
    args = parser.parse_args()

    require_gpu = os.environ.get("CALIPER_REQUIRE_GPU", "0") in ("1", "true", "TRUE", "yes")
    try:
        summary = drive(args)
    except Skip as exc:
        if require_gpu:
            print(f"caliper_node_editor_mnist_acceptance FAILED (CALIPER_REQUIRE_GPU=1): {exc}", file=sys.stderr)
            return 1
        print(f"caliper_node_editor_mnist_acceptance skipped: {exc}")
        return 77 if args.ctest else 2
    except Fail as exc:
        print(f"caliper_node_editor_mnist_acceptance FAILED: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2))
    print("caliper_node_editor_mnist_acceptance passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
