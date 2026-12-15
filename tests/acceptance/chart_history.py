#!/usr/bin/env python3
"""Real-model MNIST acceptance test of scalar and probe history.

The charts of the training series (loss, batch accuracy and Digit Trace in Class Separation, the three
robustness series in Spatial Robustness) show every recorded step from step 0 when their
instrument opens at the start of a run, during training or after the run, and then continue
live (docs/builder/time-cursor.md, Series History).

1. Run 1: Spatial Robustness is open before the run starts. The run pauses during training,
   the depth of one robustness source is lowered and raised, and Class Separation opens for
   the first time. Both instruments are read at the pause, and again after the run finishes,
   live and at a held cursor.
2. Run 2: a run of the length and probe interval of demo.toml trains to its end with neither
   instrument open. Both open for the first time after the run.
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
from class_separation_instrument import DEFAULT_DATA_DIR, EXAMPLE_DIR, find_built, stop_proc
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
    CALIPER_TEST_NO_WINDOW,
    CALIPER_TEST_RUN,
    CALIPER_USER_INSTRUMENTS_DIR,
    CALIPER_WINDOW_SIZE,
)

SKIP_CODE = 77
CHILD_EXIT_WAIT_S = 10.0  # The same child shutdown guard as demo_run_again.py.
# Run 1 has more robustness probes (441) than kDefaultLiveDepth (64) and more batch steps than
# the 4,096 kept cursor steps of panel.data. It is shorter than the default run of 13,132 steps.
LONG_RUN_STEPS = 4400
LONG_RUN_PROBE_EVERY = 10  # The default of mnist.py.
PAUSE_AFTER_STEP = LONG_RUN_STEPS // 2
# Run 2 has the steps and the probe interval of examples/mnist/demo.toml.
STOCK_RUN_STEPS = 400
STOCK_RUN_PROBE_EVERY = 2
# The wait for a run to train to a step or to its end: the guard of the Class Separation CTest entry.
TRAIN_WAIT_S = 300.0


def copy_mnist_workspace(dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(EXAMPLE_DIR / "demo.toml", dst / "demo.toml")
    shutil.copy2(EXAMPLE_DIR / "mnist.py", dst / "mnist.py")
    shutil.copytree(EXAMPLE_DIR / "instruments", dst / "instruments")
    shutil.copytree(EXAMPLE_DIR / "pieces", dst / "pieces")


def probe_steps(last: int, every: int) -> list[int]:
    # mnist.py records the untrained probe, a probe after the first batch, then one at each
    # configured interval and one after the final batch.
    steps = [0]
    if last:
        steps += [1, *range(every, last + 1, every)]
        if steps[-1] != last:
            steps.append(last)
    return sorted(set(steps))


def read_series(s: Session, panel: str, slots: tuple[str, ...]) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
    reply = s.call("panel_data", {"panel": panel})
    data = reply.get("data") or {}
    series = data.get("series") or {}
    if reply.get("error") or data.get("loading") or not all(slot in series for slot in slots):
        return None
    return {slot: (decode_values(series[slot]["x"]).copy(), decode_values(series[slot]["y"]).copy()) for slot in slots}


def check_chart(s: Session, phase: str, panel: str, slots: tuple[str, ...], *, last: int | None = None,
                at_least: int | None = None, every: int | None = None) -> dict[str, dict]:
    """Waits until each line of `panel` reaches its last step, then requires every recorded step from 0."""
    def ready():
        lines = read_series(s, panel, slots)
        if lines is None:
            return None
        for x, _ in lines.values():
            if not x.size or (last is not None and int(x[-1]) != last) or (at_least is not None and int(x[-1]) < at_least):
                return None
        return lines

    lines = s.until(f"{phase}: {panel} reaches its last step", ready)
    out: dict[str, dict] = {}
    for slot, (x, y) in lines.items():
        label = f"{phase}/{panel}/{slot}"
        if x.size != y.size or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise Fail(f"{label}: the line is not complete ({x.size} steps, {y.size} values)")
        if x[0] != 0:
            raise Fail(f"{label}: the chart starts at step {x[0]}, not at step 0 ({x[:8].tolist()})")
        end = int(x[-1])
        expected = np.arange(end + 1) if every is None else np.array(probe_steps(end, every))
        if not np.array_equal(x, expected):
            missing = sorted(set(expected.tolist()) - set(x.tolist()))[:8]
            raise Fail(f"{label}: {x.size} of {expected.size} recorded steps through {end}; first missing {missing}")
        out[slot] = {"points": int(x.size), "first": int(x[0]), "last": end, "steps": x.tolist(), "values": y.tolist()}
    return out


def check_kept(label: str, before: dict[str, dict], after: dict[str, dict]) -> None:
    """The steps that a chart showed stay the same when it shows more."""
    for slot, old in before.items():
        new = after[slot]
        for key in ("steps", "values"):
            if old[key] != new[key][:old["points"]]:
                raise Fail(f"{label}/{slot}: the recorded {key} changed")


def check_class_separation(s: Session, phase: str, every: int, through: int, *, last: int) -> dict[str, dict]:
    result = check_chart(s, phase, "digit_inspector", ("accuracy", "loss"), last=last)
    expected = probe_steps(through, every)

    def trajectory():
        data = s.call("panel_data", {"panel": "digit_inspector"}).get("data") or {}
        tensors = data.get("tensors") or {}
        trace = tensors.get("trajectory") or {}
        if data.get("loading") or "steps" not in trace or "logits" not in tensors:
            return None
        steps = decode_values(trace["steps"])
        if not steps.size or steps[-1] < through:
            return None
        return steps, trace, tensors["logits"]

    steps, trace, logits = s.until(f"{phase}: Digit Trace reaches step {through}", trajectory)
    # A pause can land on the checkpoint before or after that batch publishes its probe.
    if last + 1 > through and steps[-1] == last + 1 and (last + 1) % every == 0:
        through = last + 1
        expected = probe_steps(through, every)
    if not np.array_equal(steps, expected) or trace["shape"] != [len(expected), 10] or trace["truncated"]:
        raise Fail(f"{phase}: incomplete Digit Trace at {through}, received {steps.tolist()}")
    values = decode_values(trace["values"]).reshape(-1, 10)
    # The stock inspector selects test digit 259.
    current = decode_values(logits["values"]).reshape(-1, 10)[259]
    if not np.isfinite(values).all() or not np.array_equal(values[-1], current):
        raise Fail(f"{phase}: Digit Trace does not match the selected digit at {through}")
    result["trajectory"] = {"points": len(expected), "first": 0, "last": through,
                            "steps": steps.tolist(), "values": values.tolist()}
    return result


def check_spatial_robustness(s: Session, phase: str, every: int, **bounds) -> dict[str, dict]:
    return check_chart(s, phase, "robustness_chart", ("natural", "random", "worst"), every=every, **bounds)


class AppHarness:
    def __init__(self, app_exe: str, base_env: dict[str, str], root: Path,
                 workspace: Path, captures: Path):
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
        cmd = [app_exe, "--hidden", "--api", "--api-port", "0", "--workspace", str(workspace)]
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

def start_mnist_run(s: Session, data_dir: Path, *, steps: int, probe_every: int) -> str:
    args = ["--steps", str(steps), "--probe-every", str(probe_every), "--seed", "1", "--data-dir", str(data_dir)]
    rid = s.call("run_start", {"script": "mnist.py", "args": args})["run"]["id"]
    s.until(f"{rid} attached",
            lambda: (lambda r: r if r and r.get("attached") and r.get("state") in ("running", "finished") else None)(
                s.runs().get(rid)))
    return rid


def wait_finished(s: Session, rid: str, steps: int) -> None:
    s.until(f"{rid} finished at step {steps}",
            lambda: (lambda r: r if r and r.get("state") == "finished" and r.get("step") == steps else None)(
                s.runs().get(rid)), TRAIN_WAIT_S)


def set_depth(s: Session, source: str, depth: int) -> None:
    # source.patch waits for an approval card, which the session of agent_instrument.py does not grant.
    with open(s.approvals, "a", encoding="utf-8") as f:
        f.write("approve source.patch mcp\n")
    s.call("source_patch", {"id": source, "patch": {"history": depth}})


def hold_step(s: Session, step: int) -> None:
    cursor = s.call("cursor_set", {"step": step})["cursor"]
    if cursor["step"] != step or cursor["live"]:
        raise Fail(f"expected a held cursor at step {step}, got {cursor}")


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
    workspace = work / "workspace"
    copy_mnist_workspace(workspace)
    report: dict[str, object] = {}

    app = AppHarness(str(app_exe), base_env, work / "app", workspace, captures)
    try:
        s = app.connect(str(mcp_exe), time.monotonic() + args.start_limit_s)

        # Run 1. Spatial Robustness is open before the run starts.
        s.call("instrument_open", {"id": "spatial_robustness"})
        run1 = start_mnist_run(s, data_dir, steps=LONG_RUN_STEPS, probe_every=LONG_RUN_PROBE_EVERY)
        s.until(f"run 1 passes step {PAUSE_AFTER_STEP}",
                lambda: (s.runs().get(run1, {}).get("step") or 0) >= PAUSE_AFTER_STEP, TRAIN_WAIT_S)
        s.call("run_pause", {"op": "pause", "run": run1})
        s.until("run 1 paused", lambda: s.runs().get(run1, {}).get("state") == "paused")
        paused = int(s.runs()[run1]["step"])
        if not PAUSE_AFTER_STEP <= paused < LONG_RUN_STEPS:
            raise Fail(f"run 1 paused at step {paused}, outside its training")
        # A batch value has the step before the run's step, and the newest probe is at or after
        # the last interval before it.
        probe_floor = ((paused - 1) // LONG_RUN_PROBE_EVERY) * LONG_RUN_PROBE_EVERY
        start_spatial = check_spatial_robustness(s, "open at the start, read during training", LONG_RUN_PROBE_EVERY,
                                                 at_least=probe_floor)
        # A source whose depth an edit lowers and raises again receives every step that the
        # series view still holds. 64 is kDefaultLiveDepth.
        set_depth(s, "robust_natural", 64)
        s.until("the natural line keeps 64 steps",
                lambda: (lambda lines: lines and lines["natural"][0].size == 64)(
                    read_series(s, "robustness_chart", ("natural",))))
        set_depth(s, "robust_natural", 65536)
        check_kept("spatial robustness after its depth grew again", start_spatial,
                   check_spatial_robustness(s, "depth lowered and raised during training", LONG_RUN_PROBE_EVERY,
                                            at_least=probe_floor))
        # Class Separation opens for the first time during training.
        s.call("instrument_open", {"id": "class_separation"})
        during_class = check_class_separation(s, "open during training", LONG_RUN_PROBE_EVERY,
                                             probe_floor, last=paused - 1)
        s.call("run_pause", {"op": "resume", "run": run1})
        wait_finished(s, run1, LONG_RUN_STEPS)
        # The instrument that opened during training continued live to the end of the run.
        after_class = check_class_separation(s, "open during training, read after the run",
                                            LONG_RUN_PROBE_EVERY, LONG_RUN_STEPS, last=LONG_RUN_STEPS - 1)
        check_kept("class separation after the run", during_class, after_class)
        hold_step(s, PAUSE_AFTER_STEP)
        held_class = check_class_separation(s, "held cursor after the run", LONG_RUN_PROBE_EVERY,
                                           PAUSE_AFTER_STEP, last=PAUSE_AFTER_STEP)
        check_kept("class separation at a held cursor", held_class, after_class)
        s.call("cursor_set", {"live": True})
        s.call("instrument_open", {"id": "spatial_robustness"})
        after_spatial = check_spatial_robustness(s, "open at the start, read after the run", LONG_RUN_PROBE_EVERY,
                                                 last=LONG_RUN_STEPS)
        check_kept("spatial robustness after the run", start_spatial, after_spatial)
        report["run_1"] = {"steps": LONG_RUN_STEPS, "paused_at": paused,
                           "class_separation": {k: {f: v[f] for f in ("points", "first", "last")}
                                                for k, v in after_class.items()},
                           "spatial_robustness": {k: {f: v[f] for f in ("points", "first", "last")}
                                                  for k, v in after_spatial.items()}}

        # Run 2. Neither instrument is open while the stock run trains.
        s.call("instrument_open", {"id": "digit_occlusion"})
        run2 = start_mnist_run(s, data_dir, steps=STOCK_RUN_STEPS, probe_every=STOCK_RUN_PROBE_EVERY)
        wait_finished(s, run2, STOCK_RUN_STEPS)
        s.call("instrument_open", {"id": "class_separation"})
        late_class = check_class_separation(s, "first open after the run", STOCK_RUN_PROBE_EVERY,
                                           STOCK_RUN_STEPS, last=STOCK_RUN_STEPS - 1)
        s.call("instrument_open", {"id": "spatial_robustness"})
        late_spatial = check_spatial_robustness(s, "first open after the run", STOCK_RUN_PROBE_EVERY,
                                                last=STOCK_RUN_STEPS)
        report["run_2"] = {"steps": STOCK_RUN_STEPS,
                           "class_separation": {k: {f: v[f] for f in ("points", "first", "last")}
                                                for k, v in late_class.items()},
                           "spatial_robustness": {k: {f: v[f] for f in ("points", "first", "last")}
                                                  for k, v in late_spatial.items()}}
        (captures / "chart-history-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    finally:
        failed = sys.exc_info()[0] is not None
        try:
            app.close()
        except (Fail, OSError, subprocess.SubprocessError) as err:
            print(f"[chart-history] {err}", file=sys.stderr)
            if not failed:
                raise


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("capture_dir", nargs="?", default=str(ROOT / "build" / "chart-history-captures"))
    ap.add_argument("--app", default=os.environ.get("CALIPER_APP"))
    ap.add_argument("--mcp", default=os.environ.get("CALIPER_MCP"))
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--work", default=str(ROOT / "build" / "chart-history-work"))
    # The wait for the app's API file: the default of Session.until in agent_instrument.py.
    ap.add_argument("--start-limit-s", type=float, default=90.0)
    ap.add_argument("--ctest", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    try:
        drive(args)
    except Skip as exc:
        print(f"caliper_chart_history_acceptance skipped: {exc}", flush=True)
        return 1 if os.environ.get("CALIPER_REQUIRE_GPU") == "1" else (SKIP_CODE if args.ctest else 2)
    except Fail as exc:
        print(f"caliper_chart_history_acceptance FAILED: {exc}", file=sys.stderr, flush=True)
        return 1
    print(f"Chart evidence: {Path(args.capture_dir) / 'chart-history-report.json'}", flush=True)
    print(f"caliper_chart_history_acceptance passed in {time.monotonic() - t0:.2f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
