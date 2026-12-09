#!/usr/bin/env python3
"""The M17 demo script: saved instruments, undo history, session recovery and the instrument process.

It runs without a person in the hidden app, on the built-in MNIST demo installed by Caliper App:

1. It launches the built-in MNIST demo through the UI driver so Caliper App installs the demo
   workspace with .caliper-bundled-files.json and remembers it as the last demo workspace. It
   verifies that Class Separation is a read-only bundled original that instrument.save cannot
   overwrite.
2. It restarts the app with no explicit workspace so Caliper App automatically reopens the last
   demo workspace. It copies Class Separation, opens the copy, applies one hand edit (origin ui,
   through the command script), runs real MNIST training until live probe data and both UI panels
   are ready, and applies one agent turn of three edits (origin mcp, one turn id).
3. It stops the app with SIGTERM, starts it again with no explicit workspace, and verifies
   automatic recovery of the demo workspace, the unsaved copy, and all undo steps.
4. It runs undo and redo to both ends, asserting exact panel and control titles by ID at every
   boundary, then saves, renames, and removes the copy, verifying both disk files and occupied IDs.
5. It launches the C++ MNIST instrument in its own host process, waits for that process to produce
   its first real frame, ends that process with SIGKILL, and asserts the exact quarantine reason
   and that the app still answers a command.

It waits on files, results and app state, never for a fixed time. Exit code 0 passes, 77 skips
(no app, no torch, no Metal, no MNIST cache), 1 fails. With CALIPER_REQUIRE_GPU=1 a skip fails.

usage: m17_demo.py --app <caliper> --mcp <caliper-mcp> --work <dir> [--python <python>]
                   [--instruments <dir>] [--data-dir <mnist cache>] [--root <repository>]
                   [--limit-s <seconds>]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import tomllib
import urllib.request
from pathlib import Path

from mnist_history import HISTORY_STEPS, check_ui_data

# Named bounds and parameters from production limits, demo manifests, and existing tests.
SKIP = 77                                 # tests/CMakeLists.txt SKIP_RETURN_CODE 77
SUITE_BUDGET_S = 300.0                    # tests/CMakeLists.txt caliper_class_separation_acceptance TIMEOUT 300
PACKAGED_SUITE_BUDGET_S = 600.0           # tests/CMakeLists.txt caliper_finished_stock_acceptance TIMEOUT 600
SETUP_OFFER_LIMIT_S = 30                  # tests/acceptance/finished_stock.py "setup until offered 30"
SETUP_PYTHON_LIMIT_S = 300                # tests/acceptance/finished_stock.py "setup until done 300"
SETUP_FEATURES_LIMIT_S = 600              # tests/acceptance/finished_stock.py "setup until done 600"
HTTP_TIMEOUT_S = 30.0                     # registry/limits.toml mcp_silence_watchdog default_ms = 30000
APP_SHUTDOWN_WAIT_S = 20.0                # tests/test_api.cpp p.wait(20000) and finished_stock.py app.wait(20)
KILL_REAP_WAIT_S = 5.0                    # registry/limits.toml job_shutdown_deadline_ms = 5000
POLL_FAST_S = 0.05                        # tests/acceptance/class_separation_instrument.py startup poll
POLL_STATE_S = 0.2                        # tests/acceptance/class_separation_instrument.py AgentSession.until poll
WINDOW_SIZE = "1440x900"                  # tests/acceptance/class_separation_instrument.py CALIPER_WINDOW_SIZE

DEMO_RUN_ARGS = [                         # examples/mnist/demo.toml [run].args
    "--mode", "app", "--lr", "0.1", "--probe-every", "2", "--seed", "1",
]
PACE_ARGS = ["--pace", "0.025"]           # tests/acceptance/class_separation_instrument.py drive()
DIRECT_PROBE_PREFIX = "live:probe.class_separation."  # tests/acceptance/class_separation_instrument.py
PROBE_SHAPES = {                          # tests/acceptance/class_separation_instrument.py drive()
    f"{DIRECT_PROBE_PREFIX}logits": [512, 10],
    f"{DIRECT_PROBE_PREFIX}labels": [1, 512],
    f"{DIRECT_PROBE_PREFIX}images": [512, 784],
}
UI_DATA_SLOTS = {                         # tests/acceptance/class_separation_instrument.py drive()
    "class_projection": ("logits", "labels"),
    "digit_inspector": ("logits", "labels", "image_top", "image_bot"),
}

ORIGINAL_ID = "class_separation"
COPY_ID = "class_separation_demo"
RENAMED_ID = "class_separation_demo_renamed"
MNIST_ID = "ai.caliperapp.mnist"
TURN_ID = "m17-demo-turn-1"

ORIGINAL_TITLES = {                       # examples/mnist/instruments/class_separation/class_separation.blueprint.toml
    "class_projection": "Class-Axis Projection",
    "digit_inspector": "Test Digit Inspector",
    "step_transport": "Training Steps",
}
HAND_TITLE = "Class Projection by Hand"
HAND_TITLES = dict(ORIGINAL_TITLES, class_projection=HAND_TITLE)
AGENT_EDITS = [
    ("panel_patch", {"id": "digit_inspector", "patch": {"title": "Digit Inspector by Agent"}}),
    ("control_patch", {"id": "step_transport", "patch": {"title": "Step by Agent"}}),
    ("panel_patch", {"id": "class_projection", "patch": {"title": "Class Projection by Agent"}}),
]
AGENT_TITLES = {
    "class_projection": "Class Projection by Agent",
    "digit_inspector": "Digit Inspector by Agent",
    "step_transport": "Step by Agent",
}
EXPECTED_UNDO_STEPS = [
    ("panel.patch", 3, "mcp"),            # one agent turn of three edits
    ("panel.patch", 1, "ui"),             # one hand edit
    ("instrument.open", 1, "ui"),         # opening class_separation_demo
    ("instrument.copy", 1, "ui"),         # copying class_separation to class_separation_demo
    ("instrument.open", 1, "ui"),         # opening class_separation on MNIST demo launch
]
EXPECTED_SIGKILL_REASON = f"Instrument process exited ({-int(signal.SIGKILL)})."  # src/host/instrument_process/session.mm

META = {
    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
    "io.modelcontextprotocol/clientCapabilities": {},
    "io.modelcontextprotocol/clientInfo": {"name": "m17-demo", "version": "1"},
}
API_LINE = re.compile(r"\[api\] Caliper API on (http://127\.0\.0\.1:\d+/v0) with the session token (\S+)")


class Fail(Exception):
    pass


class Skip(Exception):
    pass


class Budget:
    """Single suite deadline so phase waits never exceed the CTest timeout."""

    def __init__(self, limit_s: float):
        self.limit_s = limit_s
        self.deadline = time.monotonic() + limit_s

    def remaining(self) -> float:
        return max(0.0, self.deadline - time.monotonic())

    def capped(self, cap_s: float, *, floor_s: float = 0.0) -> float:
        return max(floor_s, min(cap_s, self.remaining()))

    def until(self, what: str, pred, step: float = POLL_STATE_S):
        while True:
            val = pred()
            if val:
                return val
            if time.monotonic() >= self.deadline:
                raise Fail(f"{what}: exceeded suite budget ({self.limit_s:.0f} s)")
            time.sleep(min(step, self.remaining()))


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def children(ppid: int, *needles: str) -> list[int]:
    out = subprocess.run(["ps", "-axo", "pid=,ppid=,command="], capture_output=True, text=True).stdout
    found = []
    for line in out.splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3 and parts[1] == str(ppid) and all(needle in parts[2] for needle in needles):
            found.append(int(parts[0]))
    return found


def script_pids(script: Path) -> set[int]:
    out = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True).stdout
    return {int(l.split(None, 1)[0]) for l in out.splitlines() if str(script) in l and l.strip()[:1].isdigit()}


def is_packaged_app(app_path: Path) -> bool:
    resources = app_path.resolve().parent.parent / "Resources"
    return bool(list((resources / "python").glob("caliper-*.whl")))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


class Mcp:
    def __init__(self, argv: list[str], env: dict[str, str], budget: Budget):
        self.budget = budget
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, env=env)
        self.n = 0

    def request(self, method: str, params: dict, meta: dict | None = None) -> dict:
        self.n += 1
        body = dict(params, _meta=dict(META, **(meta or {})))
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

    def call_raw(self, tool: str, arguments: dict, meta: dict | None = None) -> dict:
        r = self.request("tools/call", {"name": tool, "arguments": arguments}, meta)
        res = r.get("result")
        if res is None:
            raise Fail(f"{tool}: {json.dumps(r)[:900]}")
        return res

    def call(self, tool: str, arguments: dict | None = None, meta: dict | None = None, *, allow_error: bool = False):
        res = self.call_raw(tool, arguments or {}, meta)
        if res.get("isError"):
            if allow_error:
                return res
            raise Fail(f"{tool}: {json.dumps(res)[:900]}")
        return res.get("structuredContent", {})

    def runs(self) -> dict[str, dict]:
        return {r["id"]: r for r in self.call("run_list", {}).get("runs", [])}

    def run_step(self, run_id: str) -> int:
        """The run's step, or -1 while it starts and has no open stream."""
        state = self.call("run_state", {"run": run_id}, allow_error=True)
        return -1 if state.get("isError") else int(state.get("step") or 0)

    def close(self) -> None:
        for f in (self.p.stdin, self.p.stdout):
            if f is not None:
                try:
                    f.close()
                except Exception:
                    pass
        stop(self.p, wait_s=self.budget.capped(KILL_REAP_WAIT_S, floor_s=KILL_REAP_WAIT_S))


def stop(p: subprocess.Popen | None, sig: int = signal.SIGTERM, wait_s: float = APP_SHUTDOWN_WAIT_S) -> int | None:
    """Stops a child by its pid: the signal, then SIGKILL after the wait. Returns its exit code."""
    if p is None:
        return None
    if p.poll() is None:
        p.send_signal(sig)
        try:
            p.wait(timeout=wait_s)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait(timeout=KILL_REAP_WAIT_S)
            raise Fail(f"pid {p.pid} did not end within {wait_s:.0f} s of signal {int(sig)}")
    return p.returncode


class App:
    """One hidden app instance, with its log, api.json and session token."""

    def __init__(self, a, work: Path, env: dict[str, str], extra_args: list[str], label: str, budget: Budget):
        self.work = work
        self.budget = budget
        self.log_path = work / f"app-{label}.log"
        self.api_file = work / "data" / "api.json"
        self.api_file.unlink(missing_ok=True)
        self.log = open(self.log_path, "w", encoding="utf-8")
        self.p = subprocess.Popen([a.app, "--hidden", "--api", "--api-port", "0", *extra_args],
                                  env=env, stdout=self.log, stderr=subprocess.STDOUT, text=True)

        def ready():
            if self.p.poll() is not None:
                text = self.log_path.read_text(errors="replace")
                if "no Metal device" in text or "renderer could not start" in text:
                    raise Skip("this machine has no Metal device")
                raise Fail(f"caliper ({label}) exited early ({self.p.returncode}): {text[-1200:]}")
            return self.api_file.exists() and API_LINE.search(self.log_path.read_text(errors="replace"))

        m = budget.until(f"api.json and session token ({label})", ready, POLL_FAST_S)
        renderer = re.search(r"\[renderer\] (\S+)", self.log_path.read_text(errors="replace"))
        if renderer and renderer.group(1).lower() != "metal":
            raise Skip(f"renderer is {renderer.group(1)}, not Metal")
        self.base, self.token = m.group(1), m.group(2)

    def http_raw(self, method: str, path: str, body=None) -> bytes:
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data, method=method,
                                     headers={"Authorization": f"Bearer {self.token}",
                                              "Content-Type": "application/json"})
        timeout = self.budget.capped(HTTP_TIMEOUT_S, floor_s=1.0)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()

    def http(self, method: str, path: str, body=None) -> dict:
        raw = self.http_raw(method, path, body)
        return json.loads(raw.decode() or "{}")

    def command(self, name: str, args: dict | None = None, *, ok: bool = True) -> dict:
        env = self.http("POST", f"/commands/{name}", args or {})
        if ok and not env.get("ok"):
            raise Fail(f"{name}: {json.dumps(env)[:900]}")
        return env.get("result", {}) if env.get("ok") else env

    def instruments(self) -> dict[str, dict]:
        return {i["id"]: i for i in self.http("GET", "/instruments").get("instruments", [])}

    def close(self) -> int | None:
        code = stop(self.p, wait_s=self.budget.capped(APP_SHUTDOWN_WAIT_S, floor_s=KILL_REAP_WAIT_S))
        self.log.close()
        return code


def approve(approvals: Path, *lines: str) -> None:
    with open(approvals, "a", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")


def undo_steps(history: dict) -> list[dict]:
    return history.get("undo") or []


def approved(app: App, approvals: Path, name: str, args: dict, done, budget: Budget) -> None:
    """One command from origin api. Always verifies done(), even when the command succeeds immediately."""
    env = app.http("POST", f"/commands/{name}", args)
    if env.get("ok"):
        if not done():
            raise Fail(f"{name}: succeeded immediately, but postcondition failed")
        return
    if env.get("error", {}).get("code") != "command.needs_approval":
        raise Fail(f"{name}: {json.dumps(env)[:900]}")
    approve(approvals, f"approve {name} api")
    budget.until(f"{name} after its approval", done, POLL_STATE_S)


def history_move(app: App, approvals: Path, name: str, budget: Budget) -> None:
    """One history.undo or history.redo, which changes the number of undo steps."""
    before = len(undo_steps(app.command("history.list", {})))
    approved(app, approvals, name, {},
             lambda: len(undo_steps(app.command("history.list", {}))) != before, budget)


def check_steps(history: dict, where: str) -> list[tuple]:
    """The two edit steps on top of the copy, open, and demo-launch steps."""
    steps = undo_steps(history)
    summary = [(s.get("label"), s.get("count"), s.get("origin")) for s in steps]
    if summary != EXPECTED_UNDO_STEPS:
        raise Fail(f"{where}: expected the steps {EXPECTED_UNDO_STEPS}, found {summary}")
    return summary


def titles_from_doc(doc: dict) -> dict[str, str]:
    """Exact panel and control titles keyed by ID, from blueprint.get JSON or parsed TOML."""
    found: dict[str, str] = {}
    for key in ("panel", "control"):
        items = doc.get(key) or []
        if isinstance(items, dict):
            items = [dict(v, id=k) for k, v in items.items() if isinstance(v, dict)]
        for item in items:
            if isinstance(item, dict) and isinstance(item.get("id"), str):
                found[item["id"]] = item.get("title")
    return found


def check_blueprint_state(blueprint: dict, expected_id: str, expected_titles: dict[str, str], where: str) -> None:
    if not blueprint.get("open"):
        raise Fail(f"{where}: expected open blueprint {expected_id}, got closed: {blueprint}")
    if blueprint.get("id") != expected_id:
        raise Fail(f"{where}: expected open blueprint id {expected_id!r}, got {blueprint.get('id')!r}")
    found = titles_from_doc(blueprint.get("json") or {})
    actual = {k: found.get(k) for k in expected_titles}
    if actual != expected_titles:
        raise Fail(f"{where}: expected titles {expected_titles}, got {actual}")


def check_blueprint_file(path: Path, expected_titles: dict[str, str], where: str) -> None:
    if not path.is_file():
        raise Fail(f"{where}: missing blueprint file on disk: {path}")
    parsed = tomllib.loads(path.read_text(encoding="utf-8"))
    found = titles_from_doc(parsed)
    actual = {k: found.get(k) for k in expected_titles}
    if actual != expected_titles:
        raise Fail(f"{where}: disk blueprint {path} expected titles {expected_titles}, got {actual}")


def probe_history(cg: dict) -> tuple[dict, int]:
    """Exact probe_logits StepHistory helper from tests/acceptance/class_separation_instrument.py."""
    cur = cg.get("cursor") or {}
    srcs = cg.get("sources") or []
    p_steps = 0
    for src in srcs:
        if src.get("id") == "probe_logits":
            p_steps = int(src.get("steps") or 0)
    if p_steps == 0 and srcs:
        p_steps = max(int(src.get("steps") or 0) for src in srcs)
    return cur, p_steps


def check_ui_panel_ready(mcp: Mcp, panel_id: str) -> dict:
    """Exact UI panel readiness check from tests/acceptance/class_separation_instrument.py."""
    pd = mcp.call("panel_data", {"panel": panel_id})
    data = pd.get("data") or {}
    ui_piece = data.get("ui_piece")
    if not isinstance(ui_piece, dict):
        raise Fail(f"panel {panel_id} missing ui_piece block: {json.dumps(pd)[:600]}")
    if ui_piece.get("state") != "ready":
        raise Fail(f"panel {panel_id} expected state == 'ready', got {ui_piece.get('state')!r} ({ui_piece.get('error')})")
    if ui_piece.get("error") is not None:
        raise Fail(f"panel {panel_id} reported non-null error: {ui_piece.get('error')}")
    if pd.get("error") is not None:
        raise Fail(f"panel {panel_id} reported panel error: {pd.get('error')}")
    return ui_piece


def mcp_error_code(res: dict) -> str:
    content = res.get("content") or []
    for item in content:
        text = item.get("text")
        if isinstance(text, str):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                continue
            code = (parsed.get("error") or {}).get("code")
            if isinstance(code, str):
                return code
    return ""


def drive(a) -> dict:
    root = Path(a.root).resolve()
    app_path = Path(a.app).resolve()
    mcp_path = Path(a.mcp).resolve()
    for exe in (app_path, mcp_path):
        if not exe.is_file():
            raise Skip(f"{exe} is not built")

    packaged = is_packaged_app(app_path) and not a.python
    runner_python = "" if packaged else (a.python or sys.executable)
    limit_s = a.limit_s if a.limit_s is not None else (PACKAGED_SUITE_BUDGET_S if packaged else SUITE_BUDGET_S)
    budget = Budget(limit_s)

    base_env = {
        k: v for k, v in os.environ.items()
        if k not in ("CALIPER_API", "CALIPER_AUTOLAUNCH", "CALIPER_EXIT_AFTER", "CALIPER_INSTRUMENT_PATH",
                     "CALIPER_COMMAND_SCRIPT", "CALIPER_COMMAND_RESULTS", "CALIPER_TEST_BLUEPRINT_UI",
                     "CALIPER_WORKSPACE")
        and not k.startswith("CALIPER_RUN_")
    }
    if packaged:
        base_env.pop("PYTHONPATH", None)
    else:
        base_env["PYTHONPATH"] = str(root / "python") + os.pathsep + base_env.get("PYTHONPATH", "")
        pre = subprocess.run([runner_python, "-c", "import torch, torchvision, caliper, caliper._netio, caliper._producer"],
                             env=base_env, capture_output=True, text=True)
        if pre.returncode != 0:
            raise Skip(f"Python runtime module missing: {pre.stderr.strip()[-300:]}")

    data_dir = Path(a.data_dir).expanduser().resolve()
    if not (data_dir / "MNIST" / "raw").exists():
        raise Skip(f"cached MNIST dataset not found under {data_dir}")

    work = Path(a.work).resolve()
    if work.exists():
        shutil.rmtree(work)
    for d in (work / "data", work / "user"):
        d.mkdir(parents=True)
    approvals = work / "approvals.txt"
    approvals.write_text("", encoding="utf-8")

    # Never set CALIPER_WORKSPACE: Caliper App installs the built-in MNIST demo workspace under
    # CALIPER_DATA_DIR/demos/mnist/workspace and recovers it automatically on subsequent launches.
    env = dict(
        base_env,
        CALIPER_AGENT_OFFLINE="1",
        CALIPER_HIDDEN="1",
        CALIPER_TEST_NO_WINDOW="1",
        CALIPER_TEST_RUN="1",
        CALIPER_DATA_DIR=str(work / "data"),
        CALIPER_USER_INSTRUMENTS_DIR=str(work / "user"),
        CALIPER_WINDOW_SIZE=WINDOW_SIZE,
        CALIPER_MNIST_DATA_DIR=str(data_dir),
        CALIPER_TEST_APPROVALS=str(approvals),
    )
    if runner_python:
        env["CALIPER_RUN_PYTHON"] = runner_python

    ws = work / "data" / "demos" / "mnist" / "workspace"
    report: dict = {"packaged": packaged}
    apps: list[App] = []
    mcp: Mcp | None = None
    try:
        # 1. Install the real built-in MNIST demo workspace through Caliper App's demo launcher
        #    so .caliper-bundled-files.json protects class_separation as a read-only original.
        installed_marker = work / "demo-installed"
        ui_steps: list[str] = []
        if packaged:
            ui_steps += [
                f"setup until offered {int(budget.capped(SETUP_OFFER_LIMIT_S, floor_s=1.0))}",
                "setup skip cli",
                "setup install python",
                f"setup until done {int(budget.capped(SETUP_PYTHON_LIMIT_S, floor_s=1.0))}",
                "setup install feature examples",
                f"setup until done {int(budget.capped(SETUP_FEATURES_LIMIT_S, floor_s=1.0))}",
            ]
        ui_steps += [
            "setup dismiss",
            f"patience {max(1, int(budget.remaining()))}",
            "click section:demos",
            "click demo:mnist",
            "click demo-launch:mnist",
            "page blueprint",
            f"tab {ORIGINAL_ID}",
            f"touch {installed_marker}",
        ]
        install_app = App(a, work, dict(env, CALIPER_TEST_BLUEPRINT_UI="; ".join(ui_steps)), [], "install", budget)
        apps.append(install_app)

        def demo_installed():
            if install_app.p.poll() is not None:
                text = install_app.log_path.read_text(errors="replace")
                raise Fail(f"caliper (install) exited before demo install finished ({install_app.p.returncode}): {text[-1200:]}")
            return installed_marker.exists()

        budget.until("built-in MNIST demo workspace installed", demo_installed, POLL_FAST_S)
        bundled_manifest = ws / ".caliper-bundled-files.json"
        if not bundled_manifest.is_file():
            raise Fail(f"demo installer did not write {bundled_manifest}")
        bundled_files = json.loads(bundled_manifest.read_text(encoding="utf-8"))
        bp_rel = f"instruments/{ORIGINAL_ID}/{ORIGINAL_ID}.blueprint.toml"
        if bp_rel not in bundled_files:
            raise Fail(f"{bp_rel} missing from {bundled_manifest}: {sorted(bundled_files)[:10]}")
        last_demo = (work / "data" / "demos" / "last-demo")
        if not last_demo.is_file() or last_demo.read_text(encoding="utf-8").strip() != "mnist":
            raise Fail(f"last-demo marker missing or wrong: {last_demo}")

        def original_row():
            rows = {i["id"]: i for i in install_app.command("instrument.list", {}).get("instruments", [])}
            return rows.get(ORIGINAL_ID)

        orig = budget.until("class_separation listed in installed demo workspace", original_row, POLL_STATE_S)
        if orig.get("origin") != "bundled" or orig.get("read_only") is not True:
            raise Fail(f"expected bundled read-only original for {ORIGINAL_ID}, got: {orig}")
        report["original_before_copy"] = {"origin": orig.get("origin"), "read_only": orig.get("read_only")}

        # Confirm that saving directly over the bundled original is refused with instrument.read_only.
        mcp = Mcp([str(mcp_path), "--api-file", str(install_app.api_file)], base_env, budget)
        mcp.request("server/discover", {})
        approve(approvals, "approve instrument.save mcp")
        refused = mcp.call("instrument_save", {"id": ORIGINAL_ID, "overwrite": True}, allow_error=True)
        if not refused.get("isError"):
            raise Fail(f"instrument.save unexpectedly overwrote bundled original {ORIGINAL_ID}: {refused}")
        refused_code = mcp_error_code(refused)
        if refused_code != "instrument.read_only":
            raise Fail(f"expected instrument.read_only refusing overwrite of {ORIGINAL_ID}, got {refused_code!r}: {refused}")
        if sha256_file(ws / bp_rel) != bundled_files[bp_rel]:
            raise Fail(f"bundled original {bp_rel} changed on disk after refused overwrite")
        report["original_overwrite_refused"] = refused_code

        # Stop any run that demo-launch:mnist started before closing the install session cleanly.
        for rid, info in mcp.runs().items():
            if info.get("state") not in ("exited", "failed"):
                approve(approvals, "approve run.stop mcp")
                mcp.call("run_stop", {"run": rid}, allow_error=True)
        mcp.close()
        mcp = None
        report["install_exit"] = install_app.close()
        for pid in script_pids(ws / "mnist.py"):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if not (ws / "session" / "state.json").is_file():
            raise Fail("no session checkpoint after demo install launch")

        # 2. Restart with no CALIPER_WORKSPACE: Caliper App automatically opens the last demo workspace,
        #    copies Class Separation, applies one hand edit, trains MNIST until live probe data and both
        #    UI panels are ready, and applies one agent turn of three edits.
        script, results = work / "script-1.jsonl", work / "results-1.jsonl"
        script.write_text("\n".join(json.dumps(line) for line in [
            {"name": "instrument.copy", "args": {"from": ORIGINAL_ID, "id": COPY_ID, "title": "Class Separation Demo"}},
            {"name": "instrument.open", "args": {"id": COPY_ID}},
            {"name": "panel.patch", "args": {"id": "class_projection", "patch": {"title": HAND_TITLE}}},
        ]) + "\n", encoding="utf-8")
        first = App(a, work, dict(env, CALIPER_COMMAND_SCRIPT=str(script), CALIPER_COMMAND_RESULTS=str(results)),
                    [], "first", budget)
        apps.append(first)

        def script_done():
            if first.p.poll() is not None:
                text = first.log_path.read_text(errors="replace")
                raise Fail(f"caliper (first) exited before command script finished ({first.p.returncode}): {text[-1200:]}")
            if not results.exists():
                return None
            lines = [json.loads(l) for l in results.read_text(encoding="utf-8").splitlines() if l.strip()]
            return lines if lines and lines[-1].get("done") else None

        lines = budget.until("the command script", script_done, POLL_FAST_S)
        if lines[-1].get("failed"):
            raise Fail(f"command script failed: {lines}")
        check_blueprint_state(first.command("blueprint.get", {}), COPY_ID, HAND_TITLES, "after hand edit")

        mcp = Mcp([str(mcp_path), "--api-file", str(first.api_file)], base_env, budget)
        mcp.request("server/discover", {})
        approve(approvals, "approve run.start mcp")
        run = mcp.call("run_start", {
            "script": "mnist.py",
            "args": [*DEMO_RUN_ARGS, *PACE_ARGS, "--data-dir", str(data_dir)],
        })
        run_id = run["run"]["id"]
        budget.until(
            "MNIST run attached",
            lambda: (lambda r: r and r["state"] in ("running", "exited", "finished")
                     and (r.get("attached") or r["state"] != "running"))(mcp.runs().get(run_id)),
            POLL_STATE_S,
        )

        # Reuse exact readiness predicates from tests/acceptance/class_separation_instrument.py.
        def panels_ready_now() -> bool:
            for pid in ("class_projection", "digit_inspector"):
                pd = mcp.call("panel_data", {"panel": pid}, allow_error=True)
                uip = ((pd.get("data") or {}).get("ui_piece")) if not pd.get("isError") else None
                if not isinstance(uip, dict) or uip.get("state") != "ready" or uip.get("error") is not None:
                    return False
            return True

        def history_and_panels_ready():
            cg = mcp.call("cursor_get", {})
            cur, p_steps = probe_history(cg)
            if p_steps >= HISTORY_STEPS and panels_ready_now():
                return (cur, p_steps)
            return None

        _, initial_probe_steps = budget.until(
            "probe_logits populates StepHistory and both Class Separation panels are ready",
            history_and_panels_ready,
            POLL_STATE_S,
        )
        check_ui_data(mcp, UI_DATA_SLOTS, Fail)
        for pid in ("class_projection", "digit_inspector"):
            check_ui_panel_ready(mcp, pid)
        live_catalog = {entry["id"]: entry for entry in mcp.call("catalog_list", {"kind": "live"})["entries"]}
        for source, shape in PROBE_SHAPES.items():
            if live_catalog.get(source, {}).get("shape") != shape:
                raise Fail(f"expected live probe source {source} with shape {shape}, got {live_catalog.get(source)}")
        report["live_panels_ready"] = True
        report["probe_steps_before_edits"] = initial_probe_steps

        for tool, args in AGENT_EDITS:
            approve(approvals, f"approve {tool.replace('_', '.', 1)} mcp")
            mcp.call(tool, args, {"x-codex-turn-metadata": {"turn_id": TURN_ID}})
        for pid in ("class_projection", "digit_inspector"):
            check_ui_panel_ready(mcp, pid)
        check_blueprint_state(first.command("blueprint.get", {}), COPY_ID, AGENT_TITLES, "after agent turn")
        report["before_restart"] = check_steps(mcp.call("history_list", {}), "before the restart")
        listed_before = {i["id"]: i for i in mcp.call("instrument_list", {}).get("instruments", [])}
        if not listed_before.get(COPY_ID, {}).get("dirty"):
            raise Fail(f"the copy is not unsaved before the restart: {listed_before.get(COPY_ID)}")
        report["run_step_before_restart"] = mcp.run_step(run_id)
        mcp.close()
        mcp = None
        report["first_exit"] = first.close()
        for pid in script_pids(ws / "mnist.py"):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if not (ws / "session" / "state.json").is_file():
            raise Fail("no session checkpoint after SIGTERM")

        # 3. Restart again with no CALIPER_WORKSPACE: Caliper App automatically recovers the last demo
        #    workspace, its unsaved copy, and all undo steps. Pass --instruments for C++ MNIST host check.
        extra = ["--instruments", a.instruments] if a.instruments else []
        second = App(a, work, env, extra, "second", budget)
        apps.append(second)
        history = budget.until(
            "the restored history",
            lambda: (lambda h: h if undo_steps(h) else None)(second.command("history.list", {})),
            POLL_STATE_S,
        )
        report["after_restart"] = check_steps(history, "after the restart")
        listed_after = {i["id"]: i for i in second.command("instrument.list", {})["instruments"]}
        if listed_after.get(ORIGINAL_ID, {}).get("origin") != "bundled" or not listed_after.get(ORIGINAL_ID, {}).get("read_only"):
            raise Fail(f"bundled original metadata lost after restart: {listed_after.get(ORIGINAL_ID)}")
        copy = listed_after.get(COPY_ID)
        if copy is None:
            raise Fail(f"the copy is missing after the restart: {sorted(listed_after)}")
        report["dirty_after_restart_before_open"] = bool(copy.get("dirty"))
        if not copy.get("dirty"):
            raise Fail(f"the restored copy is not unsaved after restart: {copy}")

        # 4. Undo and redo through every boundary, asserting exact panel and control titles by ID.
        check_blueprint_state(second.command("blueprint.get", {}), COPY_ID, AGENT_TITLES, "recovered before undo")

        history_move(second, approvals, "history.undo", budget)
        check_blueprint_state(second.command("blueprint.get", {}), COPY_ID, HAND_TITLES, "after 1st undo (agent turn)")

        history_move(second, approvals, "history.undo", budget)
        check_blueprint_state(second.command("blueprint.get", {}), COPY_ID, ORIGINAL_TITLES, "after 2nd undo (hand edit)")

        undone = 2
        while second.command("history.list", {}).get("can_undo"):
            history_move(second, approvals, "history.undo", budget)
            undone += 1
            if undone > len(EXPECTED_UNDO_STEPS):
                raise Fail(f"undo exceeded expected {len(EXPECTED_UNDO_STEPS)} steps")
        at_start = second.command("blueprint.get", {})
        if undone != len(EXPECTED_UNDO_STEPS) or at_start.get("open"):
            raise Fail(f"undo reached {undone} steps with blueprint state {at_start}")

        redone = 0
        while second.command("history.list", {}).get("can_redo"):
            history_move(second, approvals, "history.redo", budget)
            redone += 1
            if redone > len(EXPECTED_UNDO_STEPS):
                raise Fail(f"redo exceeded expected {len(EXPECTED_UNDO_STEPS)} steps")
            if redone == len(EXPECTED_UNDO_STEPS) - 2:
                check_blueprint_state(second.command("blueprint.get", {}), COPY_ID, ORIGINAL_TITLES,
                                      "after redo to opened copy")
            elif redone == len(EXPECTED_UNDO_STEPS) - 1:
                check_blueprint_state(second.command("blueprint.get", {}), COPY_ID, HAND_TITLES,
                                      "after redo to hand edit")
            elif redone == len(EXPECTED_UNDO_STEPS):
                check_blueprint_state(second.command("blueprint.get", {}), COPY_ID, AGENT_TITLES,
                                      "after redo to agent turn")
        if redone != len(EXPECTED_UNDO_STEPS):
            raise Fail(f"expected {len(EXPECTED_UNDO_STEPS)} redo steps, got {redone}")
        report["undo_redo"] = [undone, redone]

        def catalog_state() -> tuple[dict[str, dict], set[str]]:
            res = second.command("instrument.list", {"include_occupied": True})
            rows = {i["id"]: i for i in res.get("instruments", [])}
            occupied = set(res.get("occupied_ids") or [])
            return rows, occupied

        # Save, rename, and remove: check catalog rows, occupied_ids, and blueprint files on disk.
        approved(
            second, approvals, "instrument.save", {"id": COPY_ID, "overwrite": True},
            lambda: (lambda rows: COPY_ID in rows and not rows[COPY_ID].get("dirty"))(catalog_state()[0]),
            budget,
        )
        copy_dir = ws / "instruments" / COPY_ID
        copy_bp = copy_dir / f"{COPY_ID}.blueprint.toml"
        check_blueprint_file(copy_bp, AGENT_TITLES, "after instrument.save")

        approved(
            second, approvals, "instrument.rename", {"id": COPY_ID, "to": RENAMED_ID},
            lambda: (lambda s: RENAMED_ID in s[0] and COPY_ID not in s[0]
                     and RENAMED_ID in s[1] and COPY_ID not in s[1])(catalog_state()),
            budget,
        )
        renamed_dir = ws / "instruments" / RENAMED_ID
        renamed_bp = renamed_dir / f"{RENAMED_ID}.blueprint.toml"
        check_blueprint_file(renamed_bp, AGENT_TITLES, "after instrument.rename")
        if copy_dir.exists():
            raise Fail(f"old instrument folder still exists after rename: {copy_dir}")

        approved(
            second, approvals, "instrument.remove", {"id": RENAMED_ID},
            lambda: (lambda s: not ({COPY_ID, RENAMED_ID} & set(s[0]))
                     and not ({COPY_ID, RENAMED_ID} & s[1]))(catalog_state()),
            budget,
        )
        if copy_dir.exists() or renamed_dir.exists():
            raise Fail(f"removed instrument files still exist on disk: copy={copy_dir.exists()} renamed={renamed_dir.exists()}")
        rows_final, occupied_final = catalog_state()
        if ORIGINAL_ID not in rows_final or rows_final[ORIGINAL_ID].get("origin") != "bundled":
            raise Fail(f"bundled original missing after copy removal: {rows_final.get(ORIGINAL_ID)}")
        if {COPY_ID, RENAMED_ID} & occupied_final:
            raise Fail(f"removed IDs still occupied: {sorted(occupied_final)}")
        report["disk_and_occupied_verified"] = True

        # 5. The C++ MNIST instrument in its own host process: wait for its first real frame
        #    (!entry.process->waiting(), confirmed via launch reply and capture.png) before SIGKILL,
        #    and assert the exact exit reason for SIGKILL.
        if MNIST_ID not in second.instruments():
            raise Skip(f"{MNIST_ID} is not built (give --instruments)")
        launch_reply = second.http("POST", f"/instruments/{MNIST_ID}/launch")
        hosts = budget.until(
            "the C++ MNIST instrument host process",
            lambda: children(second.p.pid, "caliper-instrument-host", MNIST_ID),
            POLL_FAST_S,
        )
        if len(hosts) != 1:
            raise Fail(f"expected one {MNIST_ID} host process, found {hosts}")
        host_pid = hosts[0]
        report["host_pids"] = hosts

        def first_frame_ready():
            entry = second.instruments().get(MNIST_ID, {})
            if entry.get("status") in ("QUARANTINED", "FAILED", "REFUSED"):
                raise Fail(f"{MNIST_ID} faulted before producing its first frame: {entry}")
            reply = second.http("POST", f"/instruments/{MNIST_ID}/launch")
            if reply.get("status") == "ACTIVE" and reply.get("already_open") is True:
                return reply
            return None

        frame_reply = (
            launch_reply
            if launch_reply.get("status") == "ACTIVE" and launch_reply.get("already_open") is True
            else budget.until(f"{MNIST_ID} first rendered frame", first_frame_ready, POLL_STATE_S)
        )
        png = second.http_raw("GET", "/capture.png")
        if png[:8] != b"\x89PNG\r\n\x1a\n":
            raise Fail(f"capture.png on {MNIST_ID} did not return a PNG frame")
        if not alive(host_pid):
            raise Fail(f"{MNIST_ID} host pid {host_pid} exited before SIGKILL")
        report["host_first_frame"] = {"launch_status": frame_reply.get("status"), "capture_bytes": len(png)}

        os.kill(host_pid, signal.SIGKILL)
        status = budget.until(
            "the process fault",
            lambda: (lambda i: i if i.get("status") == "QUARANTINED" else None)(second.instruments().get(MNIST_ID, {})),
            POLL_STATE_S,
        )
        reason = status.get("reason")
        if reason != EXPECTED_SIGKILL_REASON:
            raise Fail(f"expected quarantine reason {EXPECTED_SIGKILL_REASON!r}, got {reason!r}")
        report["fault"] = reason
        if second.command("history.list", {}) is None or alive(host_pid):
            raise Fail("the app did not answer after the host process ended")
        report["second_exit"] = second.close()
        return report
    finally:
        if mcp is not None:
            mcp.close()
        for app in apps:
            if app.p.poll() is None:
                app.p.kill()
            app.log.close()
        for pid in script_pids(ws / "mnist.py"):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def main() -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--app", required=True)
    ap.add_argument("--mcp", required=True)
    ap.add_argument("--python", default="")
    ap.add_argument("--work", required=True)
    ap.add_argument("--instruments", default="")
    ap.add_argument("--data-dir", default=os.environ.get("CALIPER_MNIST_DATA_DIR",
                                                         str(Path.home() / ".cache" / "caliper" / "mnist")))
    ap.add_argument("--root", default=str(here.parents[1]))
    ap.add_argument("--limit-s", type=float, default=None)
    a = ap.parse_args()
    try:
        report = drive(a)
    except Skip as e:
        print(f"SKIP: {e}")
        return 1 if os.environ.get("CALIPER_REQUIRE_GPU") == "1" else SKIP
    except Fail as e:
        print(f"FAIL: {e}")
        return 1
    print("PASS " + json.dumps(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
