#!/usr/bin/env python3
"""Real-model MNIST acceptance test for retained chart history across every stock instrument.

Verifies POLISH-SPECS-2 item 4 ("Charts show the whole history whenever they open"):
1. Step 0: Open each stock MNIST instrument at step 0, verify every chart starts at step 0,
   capture frames, and verify live continuation from step 0 as training proceeds.
2. Mid-run: Train past kDefaultLiveDepth (64) with an unrelated instrument open, then open
   each stock instrument mid-run (and attach a late-subscribing viewer mid-run), verify
   every chart shows the full recorded series from step 0 first, capture frames, and verify
   live continuation.
3. After the run: Train a fresh run to completion without opening the chart instruments,
   then open each stock instrument after the run finishes (and attach a late-subscribing
   viewer post-run), verify every chart spans from step 0 to the final step both live and
   at a held cursor, and capture frames.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np

from agent_instrument import Fail, Mcp, ROOT, Session, Skip
from class_separation_instrument import (
    DEFAULT_DATA_DIR,
    EXAMPLE_DIR,
    find_built,
    inspect_png_rgba,
    stop_proc,
)
from mnist_exemplars import decode_values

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
    CALIPER_RUN_PYTHON,
    CALIPER_TEST_APPROVALS,
    CALIPER_TEST_BLUEPRINT_UI,
    CALIPER_TEST_NO_WINDOW,
    CALIPER_TEST_RUN,
    CALIPER_USER_INSTRUMENTS_DIR,
    CALIPER_WINDOW_SIZE,
)

# The Class Separation CTest entry uses the 300-second guard. This driver
# uses the same budget for startup and stream links, and the hidden UI driver.
SKIP_CODE = 77
SUITE_LIMIT_S = 300.0
CHILD_EXIT_WAIT_S = 10.0  # The same child shutdown guard as demo_run_again.py.
ACTION_WAIT_S = 45  # The same paused checkpoint and panel guards as finished_stock.py.
STEP0_RUN_STEPS = 40
MIDRUN_TOTAL_STEPS = 240
POSTRUN_TOTAL_STEPS = 140  # > 2 * kDefaultLiveDepth (64)
PROBE_EVERY = 2
# Two training steps per probe. Exceed the 64-point default live depth.
MIDRUN_TARGET_STEP = POSTRUN_TOTAL_STEPS
# Match the real-model probe pace in mnist_exemplars.py. Snapshot views use
# latest-wins delivery, while SERIES records every sample even without a viewer.
PROBE_PACE = 0.05

STOCK_INSTRUMENTS = (
    "class_separation",
    "spatial_robustness",
    "decision_boundary",
    "digit_occlusion",
    "stroke_evidence",
)

INSTRUMENT_PANELS: dict[str, tuple[str, ...]] = {
    "class_separation": ("class_projection", "digit_inspector"),
    "spatial_robustness": ("landscape", "probe_scores", "robustness_chart"),
    "decision_boundary": ("digit_selector", "morph_stage"),
    "digit_occlusion": ("probe_stage", "probe_scores"),
    "stroke_evidence": ("draw_pad", "conv_layers", "pool_inspector", "dense_layers", "evidence"),
}


def copy_mnist_workspace(dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(EXAMPLE_DIR / "demo.toml", dst / "demo.toml")
    shutil.copy2(EXAMPLE_DIR / "mnist.py", dst / "mnist.py")
    shutil.copytree(EXAMPLE_DIR / "instruments", dst / "instruments")
    shutil.copytree(EXAMPLE_DIR / "pieces", dst / "pieces")


def decode_series(panel_data: dict, slot: str) -> tuple[np.ndarray, np.ndarray]:
    series = (panel_data.get("series") or {}).get(slot)
    if not series:
        raise Fail(f"missing series slot {slot!r} in panel data: keys={sorted((panel_data.get('series') or {}).keys())}")
    x = decode_values(series["x"]).copy()
    y = decode_values(series["y"]).copy()
    if x.size != y.size:
        raise Fail(f"series {slot!r} x/y length mismatch: {x.size} vs {y.size}")
    return x, y


def assert_starts_at_zero(label: str, x: np.ndarray, y: np.ndarray, *, min_points: int = 1,
                          min_last_step: int = 0, exact_last_step: int | None = None) -> dict:
    if not x.size or x.size < min_points:
        raise Fail(f"{label}: expected at least {min_points} points, got {x.size} ({x.tolist()})")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise Fail(f"{label}: non-finite values in series (x={x[:5]}, y={y[:5]})")
    if x[0] != 0:
        raise Fail(f"{label}: chart did not start at step 0 (first={x[0]}, head={x[:8].tolist()})")
    if np.any(x != np.floor(x)) or np.any(np.diff(x) <= 0):
        raise Fail(f"{label}: expected strictly increasing integer steps: {x.tolist()}")
    if int(x[-1]) < min_last_step:
        raise Fail(f"{label}: last step {int(x[-1])} < expected {min_last_step}")
    if exact_last_step is not None and int(x[-1]) != exact_last_step:
        raise Fail(f"{label}: last step {int(x[-1])} != expected {exact_last_step}")
    return {
        "points": int(x.size), "first": int(x[0]), "last": int(x[-1]),
        "steps": x.tolist(), "values": y.tolist(),
    }


def assert_preserved_prefix(label: str, initial: dict, later: dict) -> None:
    for slot, before in initial.items():
        after = later[slot]
        for key in ("steps", "values"):
            if before[key] != after[key][:before["points"]]:
                raise Fail(f"{label}/{slot}: retained {key} changed")


def check_spatial_charts(s: Session, phase: str, *, min_points: int, min_last_step: int,
                         exact_last_step: int | None = None) -> dict[str, dict]:
    slots = ("natural", "random", "worst")

    def ready():
        reply = s.call("panel_data", {"panel": "robustness_chart"})
        data = reply.get("data") or {}
        if reply.get("error") or data.get("loading"):
            return None
        series = data.get("series") or {}
        if not all(k in series for k in slots):
            return None
        xs = {k: decode_values(series[k]["x"]) for k in slots}
        if any(not x.size or x.size < min_points or int(x[-1]) < min_last_step for x in xs.values()):
            return None
        if exact_last_step is not None and any(int(x[-1]) != exact_last_step for x in xs.values()):
            return None
        return data

    data = s.until(f"{phase}: Spatial Robustness chart ready (min_last={min_last_step})", ready, ACTION_WAIT_S)
    out: dict[str, dict] = {}
    for slot in slots:
        x, y = decode_series(data, slot)
        out[slot] = assert_starts_at_zero(
            f"{phase}/spatial_robustness/{slot}",
            x,
            y,
            min_points=min_points,
            min_last_step=min_last_step,
            exact_last_step=exact_last_step,
        )
        # MNIST publishes the untrained probe, a probe after the first batch,
        # then at each configured checkpoint and after the final batch.
        last = out[slot]["last"]
        expected = [0]
        if last:
            expected += [1, *range(PROBE_EVERY, last + 1, PROBE_EVERY)]
            if last != expected[-1]:
                expected.append(last)
        if not np.array_equal(x, expected):
            raise Fail(f"{phase}/{slot}: expected all robustness steps {expected}, got {x.tolist()}")
    return out


def series_extent(x: np.ndarray) -> list[int]:
    return [int(x.size), int(x[0]), int(x[-1])] if x.size else [0]


def check_class_separation_charts(s: Session, phase: str, *, min_batch_points: int, min_batch_last: int,
                                  min_probe_points: int, min_probe_last: int,
                                  exact_batch_last: int | None = None,
                                  exact_probe_last: int | None = None,
                                  require_initial_trace: bool = False) -> dict[str, dict]:
    needed = ("accuracy", "loss")
    last_diag: dict[str, object] = {}

    def ready():
        reply = s.call("panel_data", {"panel": "digit_inspector"})
        data = reply.get("data") or {}
        tensors = data.get("tensors") or {}
        last_diag.clear()
        last_diag.update({
            "error": reply.get("error"),
            "loading": data.get("loading"),
            "tensor_keys": sorted(tensors.keys()),
            "bound_sources": data.get("bound_sources"),
        })
        trajectory = tensors.get("trajectory") or {}
        tx = decode_values(trajectory["steps"]) if "steps" in trajectory else np.empty(0)
        if require_initial_trace and tx.size and (tx[0] != 0 or int(tx[-1]) < min_probe_last):
            raise Fail(f"{phase}: the first digit trace is incomplete: {series_extent(tx)}")
        if reply.get("error") or data.get("loading"):
            return None
        if not all("steps" in tensors.get(k, {}) for k in needed):
            return None
        ax = decode_values(tensors["accuracy"]["steps"])
        lx = decode_values(tensors["loss"]["steps"])
        last_diag["accuracy_steps"] = series_extent(ax)
        last_diag["loss_steps"] = series_extent(lx)
        if not ax.size or not lx.size or min(ax.size, lx.size) < min_batch_points:
            return None
        if int(ax[-1]) < min_batch_last or int(lx[-1]) < min_batch_last:
            return None
        if exact_batch_last is not None and (int(ax[-1]) != exact_batch_last or int(lx[-1]) != exact_batch_last):
            return None
        last_diag["trajectory_steps"] = series_extent(tx)
        if not tx.size or tx.size < min_probe_points or int(tx[-1]) < min_probe_last:
            return None
        if exact_probe_last is not None and int(tx[-1]) != exact_probe_last:
            return None
        return data

    try:
        data = s.until(f"{phase}: Class Separation charts ready (min_batch={min_batch_last})", ready, ACTION_WAIT_S)
    except Fail as err:
        raise Fail(f"{err}; diag={json.dumps(last_diag)[:1600]}") from err
    out: dict[str, dict] = {}
    for slot in ("accuracy", "loss"):
        curve = data["tensors"][slot]
        x, y = decode_values(curve["steps"]), decode_values(curve["values"])
        if curve["truncated"] or curve["shape"] != [x.size] or x.size != y.size:
            raise Fail(f"{phase}/{slot}: incomplete tensor for the training curve")
        out[slot] = assert_starts_at_zero(
            f"{phase}/class_separation/{slot}",
            x,
            y,
            min_points=min_batch_points,
            min_last_step=min_batch_last,
            exact_last_step=exact_batch_last,
        )
        if not np.array_equal(x, np.arange(out[slot]["last"] + 1)):
            raise Fail(f"{phase}/class_separation/{slot}: missing batch steps in {x.tolist()}")
    trajectory = data["tensors"]["trajectory"]
    tx = decode_values(trajectory["steps"])
    shape = trajectory["shape"]
    if shape != [tx.size, 10] or trajectory["truncated"]:
        raise Fail(f"{phase}/trajectory: expected ten complete logits for each retained step, got {shape}")
    logits = decode_values(trajectory["values"]).reshape(shape)
    if not np.isfinite(logits).all():
        raise Fail(f"{phase}/trajectory: non-finite probe logits")
    out["trajectory"] = assert_starts_at_zero(
        f"{phase}/class_separation/trajectory",
        tx,
        logits[:, 0],
        min_points=min_probe_points,
        min_last_step=min_probe_last,
        exact_last_step=exact_probe_last,
    )
    last = out["trajectory"]["last"]
    expected = [0]
    if last:
        expected += [1, *range(PROBE_EVERY, last + 1, PROBE_EVERY)]
    if not np.array_equal(tx, expected):
        raise Fail(f"{phase}/trajectory: expected all probe steps {expected}, got {tx.tolist()}")
    out["trajectory"]["values"] = logits.tolist()
    return out


def check_non_chart_instrument_clean(s: Session, instrument: str, phase: str) -> dict:
    def ready():
        for panel in INSTRUMENT_PANELS[instrument]:
            reply = s.call("panel_data", {"panel": panel})
            if reply.get("error"):
                raise Fail(f"{phase}/{instrument}/{panel} resolve error: {reply['error']}")
            piece = (reply.get("data") or {}).get("ui_piece")
            if piece and piece.get("error"):
                raise Fail(f"{phase}/{instrument}/{panel} UI piece error: {piece['error']}")
            if piece and piece.get("state") not in ("ready", None):
                return None
        return True

    s.until(f"{phase}: {instrument} UI panels clean", ready, ACTION_WAIT_S)
    if instrument == "decision_boundary":
        data = s.call("panel_data", {"panel": "digit_selector"}).get("data") or {}
        for slot in ("acc", "loss"):
            if slot in (data.get("series") or {}):
                x, y = decode_series(data, slot)
                if x.size > 0:
                    assert_starts_at_zero(f"{phase}/decision_boundary/{slot}", x, y)
    elif instrument == "digit_occlusion":
        data = s.call("panel_data", {"panel": "probe_stage"}).get("data") or {}
        if "loss" in (data.get("series") or {}):
            x, y = decode_series(data, "loss")
            if x.size > 0:
                assert_starts_at_zero(f"{phase}/digit_occlusion/loss", x, y)
    return {"ok": True}


class AppHarness:
    def __init__(self, app_exe: str, base_env: dict[str, str], root: Path,
                 workspace: Path, captures: Path, *, stream_url: str | None = None,
                 capture_chart_tabs: bool = False):
        self.root = root
        self.workspace = workspace
        self.captures = captures
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "data").mkdir(parents=True, exist_ok=True)
        (self.root / "user").mkdir(parents=True, exist_ok=True)
        self.approvals = self.root / "approvals.txt"
        self.approvals.write_text("", encoding="utf-8")
        self.app_log = self.root / "app.log"
        self.app_fh = self.app_log.open("w", encoding="utf-8")
        self.transcript = (self.root / "transcript.jsonl").open("w", encoding="utf-8")
        self.env = dict(base_env)
        self.env.update({
            CALIPER_AGENT_OFFLINE: "1",
            CALIPER_HIDDEN: "1",
            CALIPER_TEST_NO_WINDOW: "1",
            CALIPER_TEST_RUN: "1",
            CALIPER_DATA_DIR: str(self.root / "data"),
            CALIPER_USER_INSTRUMENTS_DIR: str(self.root / "user"),
            CALIPER_WINDOW_SIZE: "1440x900",
            CALIPER_TEST_APPROVALS: str(self.approvals),
        })
        if capture_chart_tabs:
            # Fractions of the tab strip in the recorded 1440 x 900 Class Separation layout.
            tabs = "ui:digit_inspector:train_tabs"
            self.env[CALIPER_TEST_BLUEPRINT_UI] = "; ".join((
                f"patience {SUITE_LIMIT_S:g}", f"wait-file {root / 'capture-loss'}",
                "page blueprint", f"click {tabs} .48 .5", "leave",
                "item ui:digit_inspector:Training_Loss present", f"touch {root / 'loss-ready'}",
                f"wait-file {root / 'capture-trace'}", f"click {tabs} .80 .5", "leave",
                "item ui:digit_inspector:Digit_#259_Probability present", f"touch {root / 'trace-ready'}",
            ))
        cmd = [app_exe, "--hidden", "--api", "--api-port", "0", "--workspace", str(workspace)]
        if stream_url:
            cmd += ["--url", stream_url]
        self.app = subprocess.Popen(cmd, env=self.env, stdout=self.app_fh, stderr=subprocess.STDOUT)
        self.mcp: Mcp | None = None
        self.session: Session | None = None
        self.closed = False

    def connect(self, mcp_exe: str, deadline: float) -> Session:
        api_file = self.root / "data" / "api.json"
        while not api_file.is_file():
            if self.app.poll() is not None:
                raise Fail(f"app exited early ({self.app.returncode}):\n{self.app_log.read_text()[-1600:]}")
            if time.monotonic() > deadline:
                raise Fail(f"timed out waiting for {api_file}:\n{self.app_log.read_text()[-1600:]}")
            time.sleep(0.05)
        self.mcp = Mcp([mcp_exe, "--api-file", str(api_file)], self.env)
        self.mcp.request("server/discover", {})
        self.session = Session(self.mcp, self.approvals, self.captures, self.transcript)
        return self.session

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.transcript.close()
        owned: dict[int, str] = {}
        try:
            if self.app.poll() is None:
                owned = app_descendants(self.app.pid)
        finally:
            try:
                if self.mcp is not None:
                    stop_proc(self.mcp.p)
            finally:
                try:
                    stop_proc(self.app)
                finally:
                    self.app_fh.close()

        if not owned:
            return
        deadline = time.monotonic() + CHILD_EXIT_WAIT_S
        left = running_children(owned)
        while left and time.monotonic() < deadline:
            time.sleep(0.1)
            left = running_children(owned)
        for pid in left:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if left:
            raise Fail(f"app {self.root.name} left child processes after shutdown: {left}")


def start_mnist_run(s: Session, data_dir: Path, *, steps: int, pace: float | None = None) -> str:
    args = [
        "--steps", str(steps),
        "--probe-every", str(PROBE_EVERY),
        "--probe-size", "512",
        "--seed", "1",
        "--data-dir", str(data_dir),
    ]
    if pace is not None:
        args += ["--pace", f"{pace:g}"]
    started = s.call("run_start", {"script": "mnist.py", "args": args})
    rid = started["run"]["id"]
    s.until(
        f"{rid} attached",
        lambda: (lambda r: r if r and r.get("attached") and r.get("state") in ("running", "finished") else None)(
            s.runs().get(rid)
        ),
        90,
    )
    return rid


def wait_stream_link(ws: Path, rid: str, deadline: float) -> str:
    link_file = ws / "runs" / rid / "link.txt"
    while time.monotonic() < deadline:
        if link_file.is_file():
            link = link_file.read_text(encoding="utf-8").strip()
            if link.startswith("ws://") or link.startswith("http://"):
                return link
        time.sleep(0.05)
    raise Fail(f"timed out waiting for stream link {link_file}")


def stop_run_cleanly(s: Session, rid: str) -> None:
    state = (s.runs().get(rid) or {}).get("state")
    if state not in (None, "exited", "failed"):
        s.call("run_stop", {"run": rid})
        s.until(f"{rid} exited", lambda: (s.runs().get(rid) or {}).get("state") in ("exited", "failed"), ACTION_WAIT_S)


def wait_class_separation_page_ready(s: Session, phase: str) -> None:
    def ready() -> bool:
        proj = (s.call("panel_data", {"panel": "class_projection"}).get("data") or {}).get("tensors") or {}
        if not all(k in proj for k in ("labels", "logits", "trajectory")):
            return False
        insp = (s.call("panel_data", {"panel": "digit_inspector"}).get("data") or {}).get("tensors") or {}
        return all(k in insp for k in ("image_top", "image_bot"))

    s.until(f"Class Separation panels uncovered ({phase})", ready, 90)


def wait_spatial_page_ready(s: Session, phase: str) -> None:
    required_landscape = ("labels", "draws", *(f"images_{i}" for i in range(8)))
    last_diag: dict[str, object] = {}

    def ready() -> bool:
        land_data = s.call("panel_data", {"panel": "landscape"}).get("data") or {}
        land = land_data.get("tensors") or {}
        scores_data = s.call("panel_data", {"panel": "probe_scores"}).get("data") or {}
        scores = scores_data.get("tensors") or {}
        got = {
            x["id"]: x["value"]
            for x in s.call("state_get", {"ids": ["sr_land_done", "sr_land_total", "sr_wrong"]})["states"]
        }
        last_diag.clear()
        last_diag.update({
            "land_loading": land_data.get("loading"),
            "land_tensors": sorted(land.keys()),
            "scores_loading": scores_data.get("loading"),
            "scores_tensors": sorted(scores.keys()),
            "states": got,
        })
        if not all(k in land for k in required_landscape):
            return False
        return (
            int(got.get("sr_land_total") or 0) > 0
            and got.get("sr_land_done") == got.get("sr_land_total")
            and int(got["sr_wrong"] if got.get("sr_wrong") is not None else -1) >= 0
        )

    try:
        s.until(f"Spatial Robustness panels uncovered ({phase})", ready, 90)
    except Fail as err:
        raise Fail(f"{err}; diag={json.dumps(last_diag)}") from err


def hold_step(s: Session, step: int) -> None:
    cursor = s.call("cursor_set", {"step": step})["cursor"]
    if cursor["step"] != step or cursor["live"]:
        raise Fail(f"expected held cursor at step {step}, got {cursor}")


def process_table() -> dict[int, tuple[int, str]]:
    processes = subprocess.run(
        ["ps", "-axo", "pid=,ppid=,lstart="], check=True, capture_output=True, text=True
    )
    table: dict[int, tuple[int, str]] = {}
    for line in processes.stdout.splitlines():
        pid, parent, started = line.split(None, 2)
        table[int(pid)] = (int(parent), started)
    return table


def app_descendants(app_pid: int) -> dict[int, str]:
    children: dict[int, list[int]] = {}
    table = process_table()
    for pid, (parent, _) in table.items():
        children.setdefault(parent, []).append(pid)
    found: dict[int, str] = {}
    pending = [app_pid]
    while pending:
        for pid in children.get(pending.pop(), ()):
            found[pid] = table[pid][1]
            pending.append(pid)
    return found


def running_children(owned: dict[int, str]) -> list[int]:
    table = process_table()
    # The start time prevents a reused process ID from becoming a cleanup target.
    return [pid for pid, started in owned.items() if pid in table and table[pid][1] == started]


def drive(args: argparse.Namespace) -> dict:
    app_exe = args.app or find_built("caliper")
    mcp_exe = args.mcp or find_built("caliper-mcp")
    for label, exe in (("caliper", app_exe), ("caliper-mcp", mcp_exe)):
        if not exe or not Path(exe).is_file():
            raise Skip(f"{label} binary is not built")

    base_env = {
        k: v for k, v in os.environ.items()
        if k not in (CALIPER_API, CALIPER_AUTOLAUNCH, CALIPER_EXIT_AFTER, CALIPER_INSTRUMENT_PATH)
        and not k.startswith("CALIPER_RUN_")
    }
    base_env["PYTHONPATH"] = str(ROOT / "python") + os.pathsep + base_env.get("PYTHONPATH", "")

    pre = subprocess.run(
        [args.python, "-c", "import numpy, torch, torchvision, caliper, caliper._netio, caliper._producer"],
        env=base_env, capture_output=True, text=True,
    )
    if pre.returncode != 0:
        raise Skip(f"Python runtime module missing: {pre.stderr.strip()[:300]}")

    if sys.platform == "darwin":
        gpu = subprocess.run(
            [args.python, "-c", "import torch; raise SystemExit(0 if torch.backends.mps.is_available() else 3)"],
            env=base_env, capture_output=True, text=True,
        )
        if gpu.returncode != 0:
            raise Skip("this machine has no Metal device")

    data_dir = Path(args.data_dir).expanduser().resolve()
    if not (data_dir / "MNIST" / "raw").exists():
        raise Skip(f"cached MNIST dataset not found under {data_dir}")

    base_env[CALIPER_RUN_PYTHON] = args.python
    base_env[CALIPER_MNIST_DATA_DIR] = str(data_dir)

    work_base = Path(args.work).resolve()
    work_base.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="run-", dir=work_base))
    captures = Path(args.capture_dir).resolve()
    captures.mkdir(parents=True, exist_ok=True)

    ws_main = work / "ws-main"
    copy_mnist_workspace(ws_main)
    deadline = time.monotonic() + args.limit_s
    report: dict[str, object] = {"step0": {}, "midrun": {}, "late_subscriber": {}, "postrun": {}}

    main_app = AppHarness(str(app_exe), base_env, work / "app-main", ws_main, captures)
    late_mid_app: AppHarness | None = None
    late_post_app: AppHarness | None = None
    try:
        s = main_app.connect(str(mcp_exe), deadline)

        # ------------------------------------------------------------------
        # Phase 1: Open each instrument at step 0, then continue live
        # ------------------------------------------------------------------
        step0_summary: dict[str, object] = {}

        # Open Class Separation before training and keep it open through the live check.
        s.call("instrument_open", {"id": "class_separation"})
        rid1a = start_mnist_run(s, data_dir, steps=STEP0_RUN_STEPS, pace=PROBE_PACE)
        s.until(
            "run1a initial probe and batch step",
            lambda: (
                (s.runs().get(rid1a, {}).get("step") or 0) >= 1
                and "logits" in ((s.call("panel_data", {"panel": "class_projection"}).get("data") or {}).get("tensors") or {})
            ),
            90,
        )
        s.call("run_pause", {"op": "pause", "run": rid1a})
        s.until("run1a paused", lambda: s.runs().get(rid1a, {}).get("state") == "paused", ACTION_WAIT_S)
        hold_step(s, 0)
        step0_summary["class_separation"] = check_class_separation_charts(
            s, "step0", min_batch_points=1, min_batch_last=0,
            min_probe_points=1, min_probe_last=0,
            exact_batch_last=0, exact_probe_last=0,
        )
        wait_class_separation_page_ready(s, "step0")
        s.capture("step0-class_separation")
        s.call("cursor_set", {"live": True})
        s.call("run_pause", {"op": "resume", "run": rid1a})
        step0_summary["class_separation_live_continuation"] = check_class_separation_charts(
            s, "step0_class_live_continuation",
            min_batch_points=10, min_batch_last=10,
            min_probe_points=4, min_probe_last=10,
        )
        assert_preserved_prefix(
            "initial class continuation", step0_summary["class_separation"],
            step0_summary["class_separation_live_continuation"],
        )
        stop_run_cleanly(s, rid1a)

        # Repeat with Spatial Robustness open before a fresh run.
        main_app.close()
        main_app = AppHarness(str(app_exe), base_env, work / "app-initial-spatial", ws_main, captures)
        s = main_app.connect(str(mcp_exe), deadline)
        s.call("instrument_open", {"id": "spatial_robustness"})
        rid1b = start_mnist_run(s, data_dir, steps=STEP0_RUN_STEPS, pace=PROBE_PACE)
        s.until("run1b reaches step 1 pre-step hold", lambda: (s.runs().get(rid1b, {}).get("step") or 0) >= 1, 90)
        s.call("run_pause", {"op": "pause", "run": rid1b})
        s.until("run1b paused", lambda: s.runs().get(rid1b, {}).get("state") == "paused", ACTION_WAIT_S)
        # Let the initial GPU program output resolve before holding its cursor.
        wait_spatial_page_ready(s, "step0")
        hold_step(s, 0)
        step0_summary["spatial_robustness"] = check_spatial_charts(
            s, "step0", min_points=1, min_last_step=0, exact_last_step=0
        )
        s.capture("step0-spatial_robustness")
        s.call("cursor_set", {"live": True})
        s.call("run_pause", {"op": "resume", "run": rid1b})
        step0_live = check_spatial_charts(s, "step0_live_continuation", min_points=4, min_last_step=10)
        assert_preserved_prefix("initial spatial continuation", step0_summary["spatial_robustness"], step0_live)
        step0_summary["live_continuation"] = step0_live
        hold_step(s, 0)
        for inst in STOCK_INSTRUMENTS:
            if inst in ("class_separation", "spatial_robustness"):
                continue
            s.call("instrument_open", {"id": inst})
            step0_summary[inst] = check_non_chart_instrument_clean(s, inst, "step0")
        report["step0"] = step0_summary
        stop_run_cleanly(s, rid1b)

        # ------------------------------------------------------------------
        # Phase 2: Open each instrument mid-run (past 64 steps) & late subscriber
        # ------------------------------------------------------------------
        main_app.close()
        main_app = AppHarness(str(app_exe), base_env, work / "app-midrun", ws_main, captures)
        s = main_app.connect(str(mcp_exe), deadline)
        s.call("instrument_open", {"id": "decision_boundary"})
        rid2 = start_mnist_run(s, data_dir, steps=MIDRUN_TOTAL_STEPS, pace=PROBE_PACE)
        stream_link2 = wait_stream_link(ws_main, rid2, deadline)
        s.until(
            f"run2 reaches step {MIDRUN_TARGET_STEP}",
            lambda: (s.runs().get(rid2, {}).get("step") or 0) >= MIDRUN_TARGET_STEP,
            90,
        )
        s.call("run_pause", {"op": "pause", "run": rid2})
        s.until("run2 paused at midrun checkpoint", lambda: s.runs().get(rid2, {}).get("state") == "paused", ACTION_WAIT_S)
        paused_step = int(s.runs().get(rid2, {}).get("step") or 0)
        if paused_step < MIDRUN_TARGET_STEP:
            raise Fail(f"expected paused_step >= {MIDRUN_TARGET_STEP}, got {paused_step}")
        paused_batch_last = paused_step - 1
        paused_probe_last = (paused_batch_last // PROBE_EVERY) * PROBE_EVERY

        # Late subscriber attaching mid-run reads retained history from step 0 first, then continues live.
        ws_late_mid = work / "ws-late-mid"
        copy_mnist_workspace(ws_late_mid)
        late_mid_app = AppHarness(
            str(app_exe), base_env, work / "app-late-mid", ws_late_mid, captures,
            stream_url=stream_link2,
        )
        s_late = late_mid_app.connect(str(mcp_exe), deadline)
        s_late.call("instrument_open", {"id": "class_separation"})
        late_class = check_class_separation_charts(
            s_late,
            "late_midrun_class_separation",
            min_batch_points=paused_step,
            min_batch_last=paused_batch_last,
            min_probe_points=10,
            min_probe_last=paused_probe_last,
            require_initial_trace=True,
        )
        wait_class_separation_page_ready(s_late, "late_midrun")
        s_late.capture("late-midrun-class_separation")
        s_late.call("instrument_open", {"id": "spatial_robustness"})
        late_initial = check_spatial_charts(
            s_late, "late_midrun_initial", min_points=10, min_last_step=paused_probe_last
        )
        wait_spatial_page_ready(s_late, "late_midrun")
        s_late.capture("late-midrun-spatial_robustness")

        # Open the other instruments while the run is still paused at its midpoint.
        midrun_summary: dict[str, object] = {}
        for inst in STOCK_INSTRUMENTS:
            if inst in ("class_separation", "spatial_robustness"):
                continue
            s.call("instrument_open", {"id": inst})
            midrun_summary[inst] = check_non_chart_instrument_clean(s, inst, "midrun")

        # Open chart instruments at the same checkpoint to verify retained backfill from step 0.
        s.call("instrument_open", {"id": "spatial_robustness"})
        spatial_opened = check_spatial_charts(
            s, "midrun_open", min_points=10, min_last_step=paused_probe_last
        )
        wait_spatial_page_ready(s, "midrun")
        s.capture("midrun-spatial_robustness")
        s.call("instrument_open", {"id": "class_separation"})
        class_opened = check_class_separation_charts(
            s,
            "midrun_open",
            min_batch_points=paused_step,
            min_batch_last=paused_batch_last,
            min_probe_points=10,
            min_probe_last=paused_probe_last,
        )
        wait_class_separation_page_ready(s, "midrun")
        s.capture("midrun-class_separation")
        assert_preserved_prefix("late mid-run spatial", late_initial, spatial_opened)
        assert_preserved_prefix("late mid-run class", late_class, class_opened)

        # Resume run2 and verify live continuation from step 0 in both the late subscriber and the main app.
        s.call("run_pause", {"op": "resume", "run": rid2})
        late_continued = check_spatial_charts(
            s_late,
            "late_midrun_continued",
            min_points=late_initial["natural"]["points"] + 1,
            min_last_step=late_initial["natural"]["last"] + 2,
        )
        assert_preserved_prefix("late spatial continuation", late_initial, late_continued)
        s_late.call("instrument_open", {"id": "class_separation"})
        late_class_continued = check_class_separation_charts(
            s_late,
            "late_midrun_class_continued",
            min_batch_points=late_class["accuracy"]["points"] + 2,
            min_batch_last=late_class["accuracy"]["last"] + 2,
            min_probe_points=late_class["trajectory"]["points"] + 1,
            min_probe_last=late_class["trajectory"]["last"] + PROBE_EVERY,
        )
        assert_preserved_prefix("late class continuation", late_class, late_class_continued)
        report["late_subscriber"]["midrun"] = {
            "spatial_initial": late_initial,
            "spatial_continued": late_continued,
            "class_initial": late_class,
            "class_continued": late_class_continued,
        }
        late_mid_app.close()
        late_mid_app = None

        class_continued = check_class_separation_charts(
            s,
            "midrun_continue",
            min_batch_points=class_opened["accuracy"]["points"] + 2,
            min_batch_last=class_opened["accuracy"]["last"] + 2,
            min_probe_points=class_opened["trajectory"]["points"] + 1,
            min_probe_last=class_opened["trajectory"]["last"] + 2,
        )
        s.call("instrument_open", {"id": "spatial_robustness"})
        spatial_continued = check_spatial_charts(
            s,
            "midrun_continue",
            min_points=spatial_opened["natural"]["points"] + 1,
            min_last_step=spatial_opened["natural"]["last"] + 2,
        )
        assert_preserved_prefix("mid-run spatial continuation", spatial_opened, spatial_continued)
        assert_preserved_prefix("mid-run class continuation", class_opened, class_continued)
        midrun_summary["spatial_robustness"] = {"opened": spatial_opened, "continued": spatial_continued}
        midrun_summary["class_separation"] = {"opened": class_opened, "continued": class_continued}

        report["midrun"] = midrun_summary
        stop_run_cleanly(s, rid2)

        # ------------------------------------------------------------------
        # Phase 3: Open each instrument after the run finishes (never opened during run)
        # ------------------------------------------------------------------
        main_app.close()
        main_app = AppHarness(str(app_exe), base_env, work / "app-postrun", ws_main, captures)
        s = main_app.connect(str(mcp_exe), deadline)
        s.call("instrument_open", {"id": "digit_occlusion"})
        rid3 = start_mnist_run(s, data_dir, steps=POSTRUN_TOTAL_STEPS)
        stream_link3 = wait_stream_link(ws_main, rid3, deadline)
        s.until(
            f"run3 finished at step {POSTRUN_TOTAL_STEPS}",
            lambda: (lambda r: r if r and r.get("state") == "finished" and r.get("step") == POSTRUN_TOTAL_STEPS else None)(
                s.runs().get(rid3)
            ),
        )

        # Post-run late subscriber attaching after completion reads retained series from step 0.
        ws_late_post = work / "ws-late-post"
        copy_mnist_workspace(ws_late_post)
        late_post_app = AppHarness(
            str(app_exe), base_env, work / "app-late-post", ws_late_post, captures,
            stream_url=stream_link3, capture_chart_tabs=True,
        )
        s_post_late = late_post_app.connect(str(mcp_exe), deadline)
        s_post_late.call("instrument_open", {"id": "class_separation"})
        report["late_subscriber"]["postrun_class_separation"] = check_class_separation_charts(
            s_post_late,
            "late_postrun_class_separation",
            min_batch_points=POSTRUN_TOTAL_STEPS,
            min_batch_last=POSTRUN_TOTAL_STEPS - 1,
            min_probe_points=20,
            min_probe_last=POSTRUN_TOTAL_STEPS,
            exact_batch_last=POSTRUN_TOTAL_STEPS - 1,
            exact_probe_last=POSTRUN_TOTAL_STEPS,
            require_initial_trace=True,
        )
        wait_class_separation_page_ready(s_post_late, "late_postrun")
        s_post_late.capture("late-postrun-class_separation")
        for tab in ("loss", "trace"):
            (late_post_app.root / f"capture-{tab}").touch()
            s_post_late.until(f"late post-run {tab} plot", (late_post_app.root / f"{tab}-ready").exists, ACTION_WAIT_S)
            s_post_late.capture(f"late-postrun-class_separation-{tab}")
        s_post_late.call("instrument_open", {"id": "spatial_robustness"})
        report["late_subscriber"]["postrun_spatial"] = check_spatial_charts(
            s_post_late,
            "late_postrun_spatial",
            min_points=20,
            min_last_step=POSTRUN_TOTAL_STEPS,
            exact_last_step=POSTRUN_TOTAL_STEPS,
        )
        late_post_app.close()
        late_post_app = None

        # Open each instrument after the run in the main app.
        postrun_summary: dict[str, object] = {}
        held_target = POSTRUN_TOTAL_STEPS // 2
        for inst in STOCK_INSTRUMENTS:
            s.call("instrument_open", {"id": inst})
            if inst == "spatial_robustness":
                s.call("cursor_set", {"live": True})
                live_res = check_spatial_charts(
                    s,
                    "postrun_live",
                    min_points=20,
                    min_last_step=POSTRUN_TOTAL_STEPS,
                    exact_last_step=POSTRUN_TOTAL_STEPS,
                )
                assert_preserved_prefix("late post-run spatial", report["late_subscriber"]["postrun_spatial"], live_res)
                wait_spatial_page_ready(s, "postrun")
                s.capture("postrun-spatial_robustness")
                hold_step(s, held_target)
                held_res = check_spatial_charts(
                    s,
                    "postrun_held",
                    min_points=10,
                    min_last_step=held_target,
                    exact_last_step=held_target,
                )
                assert_preserved_prefix("held spatial", held_res, live_res)
                s.capture("postrun-spatial_robustness-held")
                s.call("cursor_set", {"live": True})
                postrun_summary[inst] = {"live": live_res, "held": held_res}
            elif inst == "class_separation":
                s.call("cursor_set", {"live": True})
                live_res = check_class_separation_charts(
                    s,
                    "postrun_live",
                    min_batch_points=POSTRUN_TOTAL_STEPS,
                    min_batch_last=POSTRUN_TOTAL_STEPS - 1,
                    min_probe_points=20,
                    min_probe_last=POSTRUN_TOTAL_STEPS,
                    exact_batch_last=POSTRUN_TOTAL_STEPS - 1,
                    exact_probe_last=POSTRUN_TOTAL_STEPS,
                )
                assert_preserved_prefix(
                    "late post-run class", report["late_subscriber"]["postrun_class_separation"], live_res
                )
                wait_class_separation_page_ready(s, "postrun_live")
                s.capture("postrun-class_separation")
                hold_step(s, held_target)
                held_res = check_class_separation_charts(
                    s,
                    "postrun_held",
                    min_batch_points=held_target + 1,
                    min_batch_last=held_target,
                    min_probe_points=10,
                    min_probe_last=held_target,
                    exact_batch_last=held_target,
                    exact_probe_last=held_target,
                )
                assert_preserved_prefix("held class", held_res, live_res)
                wait_class_separation_page_ready(s, "postrun_held")
                s.capture("postrun-class_separation-held")
                s.call("cursor_set", {"live": True})
                postrun_summary[inst] = {"live": live_res, "held": held_res}
            else:
                postrun_summary[inst] = check_non_chart_instrument_clean(s, inst, "postrun")

        report["postrun"] = postrun_summary
        stop_run_cleanly(s, rid3)

        captures_checked: dict[str, dict] = {}
        for shot_name in (
            "step0-spatial_robustness",
            "step0-class_separation",
            "late-midrun-spatial_robustness",
            "late-midrun-class_separation",
            "late-postrun-class_separation",
            "late-postrun-class_separation-loss",
            "late-postrun-class_separation-trace",
            "midrun-spatial_robustness",
            "midrun-class_separation",
            "postrun-spatial_robustness",
            "postrun-spatial_robustness-held",
            "postrun-class_separation",
            "postrun-class_separation-held",
        ):
            shot_path = captures / f"{shot_name}.png"
            if not shot_path.is_file():
                raise Fail(f"missing capture {shot_path}")
            w, h, ctype, distinct = inspect_png_rgba(shot_path.read_bytes())
            # Apply the same PNG check as class_separation_instrument.py.
            if w < 1280 or h < 720 or distinct < 16:
                raise Fail(f"capture {shot_path} looks blank or malformed: {w}x{h} distinct={distinct}")
            captures_checked[shot_name] = {"path": str(shot_path), "width": w, "height": h,
                                           "color_type": ctype, "distinct": distinct}
        report["captures"] = captures_checked
        (captures / "chart-retained-history-report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        return report
    finally:
        failed = sys.exc_info()[0] is not None
        cleanup_error: Exception | None = None
        for app in (late_mid_app, late_post_app, main_app):
            if app is None:
                continue
            try:
                app.close()
            except (Fail, OSError, subprocess.SubprocessError) as err:
                print(f"[chart-history] {err}", file=sys.stderr)
                cleanup_error = err
        if not failed and cleanup_error is not None:
            raise cleanup_error


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("capture_dir", nargs="?", default=str(ROOT / "build" / "chart-retained-history-captures"))
    ap.add_argument("--app", default=os.environ.get("CALIPER_APP"))
    ap.add_argument("--mcp", default=os.environ.get("CALIPER_MCP"))
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--work", default=str(ROOT / "build" / "chart-retained-history-work"))
    ap.add_argument("--limit-s", type=float, default=SUITE_LIMIT_S)
    ap.add_argument("--ctest", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    try:
        drive(args)
    except Skip as exc:
        print(f"caliper_chart_retained_history_acceptance skipped: {exc}", flush=True)
        return 1 if os.environ.get("CALIPER_REQUIRE_GPU") == "1" else (SKIP_CODE if args.ctest else 2)
    except Fail as exc:
        print(f"caliper_chart_retained_history_acceptance FAILED: {exc}", file=sys.stderr, flush=True)
        return 1

    print(f"Chart evidence: {Path(args.capture_dir) / 'chart-retained-history-report.json'}", flush=True)
    print(f"caliper_chart_retained_history_acceptance passed in {time.monotonic() - t0:.2f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
