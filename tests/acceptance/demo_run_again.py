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
        [--data-dir <mnist_cache>] [--work <work_dir>] [--limit-s 240] [--ctest] [--browser]

Browser mode keeps the Open in Browser document through Run Again and waits for
the replacement run's finished event. It also captures the pinned Stroke Evidence viewer.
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
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
from typing import BinaryIO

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


def check_mnist_launch_refusal(log: BinaryIO) -> None:
    while True:
        offset = log.tell()
        line = log.readline()
        if not line.endswith(b"\n"):
            log.seek(offset)
            return
        if line.rstrip(b"\r\n") == b"[ui] stopped: MNIST launch refused":
            raise Fail("MNIST launch refused. See app.log.")


def wait_marker(path: Path, app: subprocess.Popen, app_log: Path, what: str, deadline: float,
                *, launch_log: BinaryIO | None = None) -> None:
    while True:
        if launch_log is not None:
            check_mnist_launch_refusal(launch_log)
        if path.exists():
            return
        if app.poll() is not None:
            tail = app_log.read_text(encoding="utf-8", errors="replace")[-1600:] if app_log.exists() else ""
            raise Fail(f"app exited ({app.returncode}) while waiting for {what}:\n{tail}")
        if time.monotonic() > deadline:
            tail = app_log.read_text(encoding="utf-8", errors="replace")[-1600:] if app_log.exists() else ""
            raise Fail(f"exceeded suite budget waiting for {what}:\n{tail}")
        time.sleep(0.05)


def wait_for_native_run_folder(runs_dir: Path, app: subprocess.Popen, app_log: Path,
                               deadline: float, launch_log: BinaryIO) -> None:
    while True:
        check_mnist_launch_refusal(launch_log)
        if runs_dir.is_dir() and any(runs_dir.iterdir()):
            return
        if app.poll() is not None:
            raise Fail(f"app exited ({app.returncode}) before starting mnist-1:\n{app_log.read_text()[-1600:]}")
        if time.monotonic() > deadline:
            raise Fail(f"exceeded suite budget waiting for mnist-1 run folder:\n{app_log.read_text()[-1600:]}")
        time.sleep(0.05)


def native_running_run(s: AgentSession, launch_log: BinaryIO, previous: str | None = None) -> dict | None:
    check_mnist_launch_refusal(launch_log)
    runs = s.runs()
    check_mnist_launch_refusal(launch_log)
    return next(
        (r for r in runs.values() if (previous is None or r["id"] != previous)
         and r.get("managed") and r.get("attached") and r.get("state") == "running" and (r.get("step") or 0) >= 2),
        None,
    )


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


def wait_for_finished_event(s: AgentSession, run: str) -> dict:
    cursor = s.cursor
    while True:
        reply = s.call("events_wait", {"cursor": cursor, "kinds": ["run"]})
        cursor = reply["cursor"]
        for event in reply["events"]:
            if event.get("change") != "runner" or event.get("run") != run:
                continue
            if event.get("state") == "finished":
                return event
            if event.get("state") in ("failed", "exited", "stopped"):
                raise Fail(f"Replacement run ended without finishing: {event}")
        if reply.get("lost") and not reply.get("more") and s.runs().get(run, {}).get("state") == "finished":
            raise Fail(f"The finished event for {run} left the event ring")


def browser_outcome(handoffs, *, block=True):
    event = handoffs.get(block=block)
    if isinstance(event, Exception):
        raise Fail(str(event)) from event
    if event is None:
        raise Fail("The app closed its log before the browser evidence was complete")
    if isinstance(event, bytes) and event.startswith((b"[ui] stopped", b"[ui] done", b"[live] attach failed: ")):
        raise Fail("The app stopped the UI script or refused the run attachment. See app.log.")
    return event


def browser_run_events(s: AgentSession, run: str, handoffs, clicked: Path | None = None,
                       on_launch: Callable[[dict], None] | None = None) -> dict:
    cursor = s.cursor
    launch = finish = None
    click = None
    while True:
        try:
            while True:
                event = browser_outcome(handoffs, block=False)
                if isinstance(event, dict):
                    raise Fail("The browser finished before the driver sent the replacement run events")
                if clicked and event == f"[ui] touch {clicked.name}".encode():
                    if not clicked.is_file():
                        raise Fail("The app did not record the Run Again click")
                    click = clicked.name
                    clicked = None
        except Empty:
            pass
        if finish is not None and clicked is None:
            events = {"launch": launch, "finish": finish}
            if click is not None:
                events["click"] = click
            return events
        reply = s.call("events_wait", {"cursor": cursor, "kinds": ["run"]})
        cursor = reply["cursor"]
        s.cursor = cursor
        if reply.get("lost"):
            raise Fail(f"The runner event sequence overflowed for {run}")
        for event in reply["events"]:
            if event.get("change") != "runner" or event.get("run") != run:
                continue
            if event.get("state") == "starting" and launch is None:
                launch = event
                if on_launch is not None:
                    on_launch(event)
            elif event.get("state") == "finished":
                if launch is None:
                    raise Fail(f"The finished run has no launch event: {run}")
                finish = event
            elif event.get("state") in ("failed", "exited", "stopped"):
                raise Fail(f"The run ended before its finish event: {run}")


def drive(args: argparse.Namespace) -> dict:
    app_exe = args.app or find_built("caliper")
    mcp_exe = args.mcp or find_built("caliper-mcp")
    for label, exe in (("caliper", app_exe), ("caliper-mcp", mcp_exe)):
        if not exe or not Path(exe).is_file():
            raise Skip(f"{label} binary is not built")

    if args.browser:
        if not shutil.which("node") or not (ROOT / "web/node_modules/@playwright/test").exists():
            raise Skip("the browser session requires Node and the web Playwright dependencies")
        sys.path.insert(0, str(ROOT / "tests/programmable_graphics"))
        import viewer_driver as viewer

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

    browser_gate = work / "open-browser"
    restart_gate = work / "restart-after-browser"
    browser_link = work / "browser-link"
    browser_steps = [f"wait-file {browser_gate}", "click page:browser", "leave", f"wait-file {restart_gate}"]
    ui_steps = [
        "setup dismiss",
        "patience event" if args.browser else f"patience {args.limit_s:g}",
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
        *(() if args.browser else ("wait 5",)),
        "shot before-run-again",
        *(browser_steps if args.browser else ()),
        "click page:run-again",
        "item page:run-again absent",
        "cards 0",
        f"touch {work / 'run_again_clicked'}",
        # While run 2 is live: Run Again stays absent and no approval card waits; capture after-run-again.png.
        f"wait-file {work / 'run2_live'}",
        "cards 0",
        "item page:run-again absent",
        "leave",
        *(() if args.browser else ("wait 5",)),
        "shot after-run-again",
        f"touch {work / 'run2_captured'}",
        f"wait-file {work / 'end'}",
        "quit",
    ]

    if args.browser:
        ui_steps = [
            "patience event", "setup dismiss", "click section:demos", "click demo:mnist",
            "click demo-launch:mnist", "page blueprint", "tab class_separation",
            f"touch {work / 'demo_open'}",
            f"wait-file {work / 'run1_finished'}", "item page:run-again present", "leave", "shot-event before-run-again",
            *browser_steps,
            "click page:run-again", f"touch {work / 'run_again_clicked'}",
            f"wait-file {work / 'run2_finished'}", "leave", "shot-event after-run-again",
            f"touch {work / 'run2_captured'}", f"wait-file {work / 'end'}", "quit",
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

    if args.browser:
        app_env["CALIPER_TEST_OPEN_URL"] = str(browser_link)

    demo_ws = work / "data" / "demos" / "mnist" / "workspace"
    runs_dir = demo_ws / "runs"
    app: subprocess.Popen | None = None
    mcp: McpClient | None = None
    pids: set[int] = set()
    app_fh = app_log.open("wb")
    launch_log = None
    browser_scope = ExitStack()
    api_reader = log_reader = None
    browser_readers = []
    browser_result = None
    transcript = (work / "transcript.jsonl").open("w", encoding="utf-8")
    suite_deadline = float("inf") if args.browser else time.monotonic() + args.limit_s

    def remaining_s(what: str) -> float:
        rem = suite_deadline - time.monotonic()
        if rem <= 0:
            raise Fail(f"exceeded suite budget ({args.limit_s:g} s) before {what}")
        return rem

    def read_browser(browser, mode):
        def read():
            try:
                handoffs.put(viewer.page_result(browser, "webgpu", mode))
            except Exception as error:
                handoffs.put(error)
        reader = Thread(target=read)
        reader.start()
        browser_readers.append(reader)

    def browser_reply():
        while True:
            outcome = browser_outcome(handoffs)
            if isinstance(outcome, dict):
                return outcome

    try:
        app = subprocess.Popen(
            [str(app_exe), "--hidden", "--api", "--api-port", "0"],
            env=app_env,
            stdout=subprocess.PIPE if args.browser else app_fh,
            stderr=subprocess.PIPE if args.browser else subprocess.STDOUT,
        )
        if args.browser:
            handoffs = Queue()
            api_outcome = Event()
            api_reader = Thread(target=viewer.wait_for_api, args=(app.stdout, api_outcome))
            log_reader = Thread(target=viewer.drain_app_log, args=(app.stderr, app_fh, handoffs, api_outcome, True))
            api_reader.start()
            log_reader.start()
        api_file = work / "data" / "api.json"
        if args.browser:
            api_outcome.wait()
            if not api_file.is_file():
                raise Fail("The app did not start its API. See app.log.")
            viewer.wait_for_marker(handoffs, work / "demo_open")
            mcp = McpClient([str(mcp_exe), "--api-file", str(api_file)], app_env)
            mcp.request("initialize", {})
            s = AgentSession(mcp, approvals, transcript)
            first = browser_run_events(s, "mnist-1", handoffs)
            (work / "run1_finished").touch()
            url = viewer.open_in_browser(handoffs, browser_gate, browser_link, "class_separation")
            with viewer.browser_page(url, "webgpu", "run-again", session=True, captures=capture_dir) as browser:
                viewer.send(browser, "mnist-1")
                read_browser(browser, "before Run Again")
                before = browser_reply()
                read_browser(browser, "finished replacement")
                restart_gate.touch()
                second = browser_run_events(
                    s, "mnist-2", handoffs, work / "run_again_clicked",
                    on_launch=lambda event: viewer.send(browser, json.dumps(event)),
                )
                viewer.send(browser, json.dumps(second))
                after = browser_reply()
            runs = s.runs()
            if runs["mnist-1"].get("attached") or not runs["mnist-2"].get("attached"):
                raise Fail("Run Again did not replace the attached run")
            (work / "run2_finished").touch()
            viewer.wait_for_marker(handoffs, work / "run2_captured")
            s.call("instrument_open", {"id": "stroke_evidence"})
            viewer_url = json.loads(api_file.read_text())["blueprint_url"] + "&instrument=stroke_evidence"
            with viewer.browser_page(viewer_url, "webgpu", "read-only", captures=capture_dir) as pinned:
                read_browser(pinned, "read-only Stroke Evidence")
                read_only = browser_reply()
            browser_result = {"before": before, "first_events": first, "after": after,
                              "finished_event": second["finish"], "viewer": read_only}
            (capture_dir / "browser-run-again.json").write_text(json.dumps(browser_result, indent=2) + "\n")
            (work / "end").touch()
            if app.wait() != 0:
                raise Fail(f"app exited with code {app.returncode}")
            log_reader.join()
            if "[ui] done" not in app_log.read_text(encoding="utf-8", errors="replace"):
                raise Fail("UI script did not finish cleanly")
            return {"run1_id": "mnist-1", "run2_id": "mnist-2", "browser": browser_result}

        launch_log = app_log.open("rb")
        wait_marker(api_file, app, app_log, "api.json", suite_deadline, launch_log=launch_log)

        # Wait until the built-in demo launch switches the workspace and starts run 1 before attaching MCP.
        wait_for_native_run_folder(runs_dir, app, app_log, suite_deadline, launch_log)

        mcp = McpClient([str(mcp_exe), "--api-file", str(api_file)], app_env)
        mcp.request("initialize", {})
        s = AgentSession(mcp, approvals, transcript)

        # 1. Run 1 live (running): Run Again must be absent.
        run1 = s.until(
            "mnist-1 running",
            lambda: native_running_run(s, launch_log),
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
        wait_marker(work / "run_again_clicked", app, app_log, "run_again_clicked", suite_deadline, launch_log=launch_log)

        # 4. Run 2 starts from step 0, hides Run Again, preserves mnist-1, and becomes the followed run.
        run2 = s.until(
            "mnist-2 running and attached",
            lambda: native_running_run(s, launch_log, rid1),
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

        if log_reader:
            log_reader.join()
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
        if launch_log is not None:
            launch_log.close()
        browser_scope.__exit__(*sys.exc_info())
        browser_link.unlink(missing_ok=True)
        try:
            pids.update(pids_of(demo_ws / "mnist.py"))
        except Exception:
            pass
        transcript.close()
        if mcp is not None:
            mcp.close()
            if args.browser:
                mcp.p.wait()
            else:
                stop_proc(mcp.p)
        (work / "end").touch()
        if args.browser:
            if app is not None and app.poll() is None:
                app.terminate()
                app.wait()
        else:
            stop_proc(app)
        if api_reader:
            api_reader.join()
        if log_reader:
            log_reader.join()
        app_fh.close()
        for reader in browser_readers:
            reader.join()
        try:
            pids.update(pids_of(demo_ws / "mnist.py"))
        except Exception:
            pass
        if not args.browser:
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
    ap.add_argument("--browser", action="store_true")
    args = ap.parse_args()

    suite = "caliper_browser_run_again_acceptance" if args.browser else "caliper_demo_run_again_acceptance"
    t0 = time.monotonic()
    try:
        summary = drive(args)
        summary["elapsed_s"] = round(time.monotonic() - t0, 2)
    except Skip as exc:
        print(f"{suite} skipped: {exc}", flush=True)
        return 1 if os.environ.get("CALIPER_REQUIRE_GPU") == "1" else (SKIP_CODE if args.ctest else 2)
    except Fail as exc:
        print(f"{suite} FAILED: {exc}", file=sys.stderr, flush=True)
        return 1

    print(json.dumps(summary, indent=2), flush=True)
    print(f"{suite} passed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
