#!/usr/bin/env python3
"""End-to-end acceptance test for the built-in MNIST demo Run Again control.

Drives the real hidden Caliper App and ``caliper-mcp`` on the shipped built-in
MNIST demo (``examples/mnist/``):

1. Launches the built-in MNIST demo from the landing screen (direct start #302),
   confirming zero review cards and that ``page:run-again`` is absent while
   ``mnist-1`` is ``running`` and while it is ``paused``.
2. Resumes ``mnist-1`` to completion (step 400, ``state == "finished"``) and
   verifies that ``Run Again`` (``page:run-again``) appears in the page bar,
   capturing ``before-run-again.png``.
3. Clicks ``page:run-again`` and verifies:
   - zero approval cards appear (``cards 0``);
   - ``page:run-again`` hides while ``mnist-2`` is live;
   - ``runs/mnist-1`` remains on disk and ``mnist-1`` remains in ``run.list``;
   - ``mnist-2`` starts from step 0, becomes attached, and the open instrument
     follows ``mnist-2`` live, capturing ``after-run-again.png``.

Usage:
    python tests/acceptance/demo_run_again.py [<capture_dir>]
        [--app <caliper>] [--mcp <caliper-mcp>] [--python <python>]
        [--data-dir <mnist_cache>] [--work <work_dir>] [--limit-s 240] [--ctest]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from class_separation_instrument import (
    AgentSession,
    DEFAULT_DATA_DIR,
    EXAMPLE_DIR,
    Fail,
    McpClient,
    ROOT,
    Skip,
    alive,
    find_built,
    inspect_png_rgba,
    pids_of,
    stop_proc,
)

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
    CALIPER_TEST_BLUEPRINT_UI_SHOTS,
    CALIPER_TEST_NO_WINDOW,
    CALIPER_TEST_RUN,
    CALIPER_USER_INSTRUMENTS_DIR,
    CALIPER_WINDOW_SIZE,
)


# Named bounds from existing acceptance suites and demo manifests (examples/mnist/demo.toml --steps 400).
SKIP_CODE = 77                  # tests/CMakeLists.txt SKIP_RETURN_CODE 77
SUITE_LIMIT_S = 240.0           # tests/acceptance/class_separation_instrument.py --limit-s 240
APP_SHUTDOWN_WAIT_S = 20.0      # tests/test_api.cpp p.wait(20000) and tests/acceptance/m17_demo.py
CHILD_EXIT_WAIT_S = 10.0        # tests/acceptance/class_separation_instrument.py post-shutdown child reap
DEMO_STEPS = 400                # examples/mnist/demo.toml --steps 400


def wait_marker(path: Path, app: subprocess.Popen, app_log: Path, what: str, deadline: float) -> None:
    while not path.exists():
        if app.poll() is not None:
            tail = app_log.read_text(encoding="utf-8", errors="replace")[-1600:] if app_log.exists() else ""
            raise Fail(f"app exited ({app.returncode}) while waiting for {what}:\n{tail}")
        if time.monotonic() > deadline:
            tail = app_log.read_text(encoding="utf-8", errors="replace")[-1600:] if app_log.exists() else ""
            raise Fail(f"exceeded suite budget waiting for {what}:\n{tail}")
        time.sleep(0.05)


def check_ui_panel_ready(s: AgentSession, panel: str) -> dict:
    reply = s.call("panel_data", {"panel": panel})
    data = reply.get("data") or {}
    gate = reply.get("source_gate") or {}
    if reply.get("error") or gate.get("unavailable") or data.get("loading"):
        raise Fail(f"{panel} is not ready: error={reply.get('error')} gate={gate}")
    piece = data.get("ui_piece")
    if piece and (piece.get("state") != "ready" or piece.get("error")):
        raise Fail(f"{panel} UI piece error: {piece}")
    return data


def drive(args: argparse.Namespace) -> dict:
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
            raise Fail(f"missing built-in MNIST demo file: {EXAMPLE_DIR / rel}")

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
    capture_dir = Path(args.capture_dir).resolve()
    capture_dir.mkdir(parents=True, exist_ok=True)
    for png in ("before-run-again.png", "after-run-again.png"):
        (capture_dir / png).unlink(missing_ok=True)

    approvals = work / "approvals.txt"
    approvals.write_text("", encoding="utf-8")
    app_log = work / "app.log"

    ui_steps = [
        "setup dismiss",
        f"patience {args.limit_s:g}",
        "click section:demos",
        "click demo:mnist",
        "click demo-launch:mnist",
        "page blueprint",
        "tab class_separation",
        # While run 1 is running: Run Again must be absent and no approval card may wait.
        f"wait-file {work / 'run1_running'}",
        "cards 0",
        "item page:run-again absent",
        f"touch {work / 'run1_running_checked'}",
        # While run 1 is paused: Run Again must remain absent.
        f"wait-file {work / 'run1_paused'}",
        "item page:run-again absent",
        f"touch {work / 'run1_paused_checked'}",
        # Once run 1 finishes: Run Again appears in the page bar; capture, click, and verify it hides.
        f"wait-file {work / 'run1_finished'}",
        "item page:run-again present",
        "leave",
        "wait 5",
        "shot before-run-again",
        "click page:run-again",
        "item page:run-again absent",
        "cards 0",
        f"touch {work / 'run_again_clicked'}",
        # While run 2 is live: Run Again stays absent and no approval card waits; capture after-run-again.png.
        f"wait-file {work / 'run2_live'}",
        "cards 0",
        "item page:run-again absent",
        "leave",
        "wait 5",
        "shot after-run-again",
        f"touch {work / 'run2_captured'}",
        f"wait-file {work / 'end'}",
        "quit",
    ]

    app_env = dict(env)
    app_env.update({
        CALIPER_AGENT_OFFLINE: "1",
        CALIPER_HIDDEN: "1",
        CALIPER_TEST_NO_WINDOW: "1",
        CALIPER_TEST_RUN: "1",
        CALIPER_DATA_DIR: str(work / "data"),
        CALIPER_USER_INSTRUMENTS_DIR: str(work / "user"),
        CALIPER_WINDOW_SIZE: "1440x900",
        CALIPER_RUN_PYTHON: args.python,
        CALIPER_MNIST_DATA_DIR: str(data_dir),
        CALIPER_TEST_APPROVALS: str(approvals),
        CALIPER_TEST_BLUEPRINT_UI: "; ".join(ui_steps),
        CALIPER_TEST_BLUEPRINT_UI_SHOTS: str(capture_dir),
    })

    demo_ws = work / "data" / "demos" / "mnist" / "workspace"
    runs_dir = demo_ws / "runs"
    app: subprocess.Popen | None = None
    mcp: McpClient | None = None
    pids: set[int] = set()
    app_fh = app_log.open("w", encoding="utf-8")
    transcript = (work / "transcript.jsonl").open("w", encoding="utf-8")
    suite_deadline = time.monotonic() + args.limit_s

    def remaining_s(what: str) -> float:
        rem = suite_deadline - time.monotonic()
        if rem <= 0:
            raise Fail(f"exceeded suite budget ({args.limit_s:g} s) before {what}")
        return rem

    try:
        app = subprocess.Popen(
            [str(app_exe), "--hidden", "--api", "--api-port", "0"],
            env=app_env,
            stdout=app_fh,
            stderr=subprocess.STDOUT,
        )
        api_file = work / "data" / "api.json"
        wait_marker(api_file, app, app_log, "api.json", suite_deadline)

        # Wait until the built-in demo launch switches the workspace and starts run 1 before attaching MCP.
        while not (runs_dir.is_dir() and any(runs_dir.iterdir())):
            if app.poll() is not None:
                raise Fail(f"app exited ({app.returncode}) before starting mnist-1:\n{app_log.read_text()[-1600:]}")
            if time.monotonic() > suite_deadline:
                raise Fail(f"exceeded suite budget waiting for mnist-1 run folder:\n{app_log.read_text()[-1600:]}")
            time.sleep(0.05)

        mcp = McpClient([str(mcp_exe), "--api-file", str(api_file)], app_env)
        mcp.request("initialize", {})
        s = AgentSession(mcp, approvals, transcript)

        # 1. Run 1 live (running): Run Again must be absent.
        run1 = s.until(
            "mnist-1 running",
            lambda: next(
                (r for r in s.runs().values() if r.get("managed") and r.get("attached")
                 and r.get("state") == "running" and (r.get("step") or 0) >= 2),
                None,
            ),
            limit=remaining_s("mnist-1 running"),
        )
        rid1 = run1["id"]
        if rid1 != "mnist-1":
            raise Fail(f"expected first built-in demo run id 'mnist-1', got {rid1!r}")
        pids.update(pids_of(demo_ws / "mnist.py"))
        (work / "run1_running").touch()
        wait_marker(work / "run1_running_checked", app, app_log, "run1_running_checked", suite_deadline)

        # 2. Run 1 paused: Run Again must stay absent.
        s.call("run_pause", {"op": "pause", "run": rid1})
        s.until("mnist-1 paused", lambda: s.runs().get(rid1, {}).get("state") == "paused",
                limit=remaining_s("mnist-1 paused"))
        (work / "run1_paused").touch()
        wait_marker(work / "run1_paused_checked", app, app_log, "run1_paused_checked", suite_deadline)

        # 3. Resume run 1 to finished (step 400), then capture before-run-again.png and click Run Again.
        s.call("run_pause", {"op": "resume", "run": rid1})
        run1_done = s.until(
            f"mnist-1 finished at step {DEMO_STEPS}",
            lambda: (lambda r: r if r and r.get("state") == "finished" and r.get("step") == DEMO_STEPS else None)(
                s.runs().get(rid1)
            ),
            limit=remaining_s("mnist-1 finished"),
        )
        s.until(
            f"class_separation ready at step {DEMO_STEPS}",
            lambda: all(
                not ((s.call("panel_data", {"panel": p}).get("data") or {}).get("loading"))
                for p in ("class_projection", "digit_inspector")
            ),
            limit=remaining_s("class_separation ready"),
        )
        (work / "run1_finished").touch()
        wait_marker(work / "run_again_clicked", app, app_log, "run_again_clicked", suite_deadline)

        # 4. Run 2 starts from step 0, hides Run Again, preserves mnist-1, and becomes the followed run.
        run2 = s.until(
            "mnist-2 running and attached",
            lambda: next(
                (r for r in s.runs().values() if r["id"] != rid1 and r.get("managed") and r.get("attached")
                 and r.get("state") == "running" and (r.get("step") or 0) >= 2),
                None,
            ),
            limit=remaining_s("mnist-2 running"),
        )
        rid2 = run2["id"]
        if rid2 != "mnist-2":
            raise Fail(f"expected second built-in demo run id 'mnist-2', got {rid2!r}")
        pids.update(pids_of(demo_ws / "mnist.py"))

        def run2_followed():
            cursor_reply = s.call("cursor_get", {})
            cursor = cursor_reply.get("cursor") or {}
            sources = {src["id"]: src for src in cursor_reply.get("sources") or []}
            acc = sources.get("accuracy")
            logits = sources.get("probe_logits")
            if not cursor.get("live"):
                return None
            if not acc or acc.get("first") != 0 or acc.get("last", DEMO_STEPS) >= DEMO_STEPS - 1 or acc.get("last", -1) < 1:
                return None
            if not logits or logits.get("first") != 0 or logits.get("last", DEMO_STEPS) >= DEMO_STEPS or logits.get("last", -1) < 2:
                return None
            for p in ("class_projection", "digit_inspector"):
                d = s.call("panel_data", {"panel": p}).get("data") or {}
                if d.get("loading") or (d.get("ui_piece") or {}).get("state") != "ready":
                    return None
            return cursor_reply

        run2_cursor = s.until("instrument following mnist-2 from step 0", run2_followed,
                              limit=remaining_s("instrument following mnist-2"))
        run2_step_observed = run2_cursor["cursor"]["step"]
        if run2_step_observed >= DEMO_STEPS:
            raise Fail(f"expected instrument cursor on mnist-2 below step {DEMO_STEPS}, got {run2_cursor}")

        all_runs = s.runs()
        if rid1 not in all_runs:
            raise Fail(f"earlier run {rid1} disappeared from run.list: {list(all_runs)}")
        if all_runs[rid1].get("state") != "finished" or all_runs[rid1].get("attached"):
            raise Fail(f"unexpected state for earlier run {rid1}: {all_runs[rid1]}")
        if not (runs_dir / rid1).is_dir():
            raise Fail(f"earlier run folder missing: {runs_dir / rid1}")
        if not (runs_dir / rid2).is_dir():
            raise Fail(f"new run folder missing: {runs_dir / rid2}")

        check_ui_panel_ready(s, "class_projection")
        check_ui_panel_ready(s, "digit_inspector")

        (work / "run2_live").touch()
        wait_marker(work / "run2_captured", app, app_log, "run2_captured", suite_deadline)

        (work / "end").touch()
        try:
            rc = app.wait(timeout=APP_SHUTDOWN_WAIT_S)
        except subprocess.TimeoutExpired:
            stop_proc(app)
            raise Fail(f"app did not exit cleanly after quit:\n{app_log.read_text()[-1600:]}")
        if rc != 0:
            raise Fail(f"app exited with code {rc}:\n{app_log.read_text()[-1600:]}")

        log_text = app_log.read_text(encoding="utf-8", errors="replace")
        if "[ui] done" not in log_text:
            raise Fail(f"UI script did not finish cleanly:\n{log_text[-1600:]}")

        captures_info = {}
        for name in ("before-run-again", "after-run-again"):
            shot_path = capture_dir / f"{name}.png"
            if not shot_path.is_file():
                raise Fail(f"missing capture {shot_path}")
            w, h, ctype, distinct = inspect_png_rgba(shot_path.read_bytes())
            if w <= 0 or h <= 0 or distinct <= 1:
                raise Fail(f"capture {shot_path} looks blank or malformed: {w}x{h} distinct={distinct}")
            captures_info[name] = {
                "path": str(shot_path),
                "width": w,
                "height": h,
                "color_type": ctype,
                "distinct": distinct,
            }

        return {
            "run1_id": rid1,
            "run1_final_step": run1_done["step"],
            "run2_id": rid2,
            "run2_observed_step": run2_step_observed,
            "run_list_ids": sorted(all_runs.keys()),
            "run1_folder_kept": (runs_dir / rid1).is_dir(),
            "run2_folder_created": (runs_dir / rid2).is_dir(),
            "captures": captures_info,
        }
    finally:
        primary_exc = sys.exc_info()[0]
        try:
            pids.update(pids_of(demo_ws / "mnist.py"))
        except Exception:
            pass
        transcript.close()
        if mcp is not None:
            mcp.close()
            stop_proc(mcp.p)
        (work / "end").touch()
        stop_proc(app)
        app_fh.close()
        try:
            pids.update(pids_of(demo_ws / "mnist.py"))
        except Exception:
            pass
        deadline = time.monotonic() + CHILD_EXIT_WAIT_S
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
    ap.add_argument("capture_dir", nargs="?", default=str(ROOT / "build" / "demo-run-again-captures"))
    ap.add_argument("--app", default=os.environ.get("CALIPER_APP"))
    ap.add_argument("--mcp", default=os.environ.get("CALIPER_MCP"))
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--work", default=str(ROOT / "build" / "demo-run-again-work"))
    ap.add_argument("--limit-s", type=float, default=SUITE_LIMIT_S)
    ap.add_argument("--ctest", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    try:
        summary = drive(args)
        summary["elapsed_s"] = round(time.monotonic() - t0, 2)
    except Skip as exc:
        print(f"caliper_demo_run_again_acceptance skipped: {exc}", flush=True)
        return 1 if os.environ.get("CALIPER_REQUIRE_GPU") == "1" else (SKIP_CODE if args.ctest else 2)
    except Fail as exc:
        print(f"caliper_demo_run_again_acceptance FAILED: {exc}", file=sys.stderr, flush=True)
        return 1

    print(json.dumps(summary, indent=2), flush=True)
    print("caliper_demo_run_again_acceptance passed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
