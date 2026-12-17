#!/usr/bin/env python3
"""The M17 demo script: saved instruments, undo history, session recovery and the instrument process.

It runs in the hidden app on one hallmark instrument from the built-in MNIST demo:

1. It launches the built-in MNIST demo through the UI driver so Caliper App installs the demo
   workspace with .caliper-bundled-files.json and remembers it as the last demo workspace. It
   verifies that the selected instrument is a read-only bundled original that instrument.save cannot
   overwrite.
2. It opens the installed demo workspace with its command script. It copies the instrument, opens the copy, applies one hand edit (origin ui,
   through the command script), waits for live MNIST data in the copy, and applies three agent edits
   in two turns on one MCP connection.
3. It checks that the app exits cleanly on SIGTERM, starts it with no explicit workspace, and verifies
   automatic recovery of the demo workspace, the unsaved copy in the app, and all undo steps.
4. It runs undo and redo to both ends, asserting exact panel and control titles by ID at every
   boundary, then saves, renames, and removes the copy, verifying both disk files and occupied IDs.
5. It launches the C++ MNIST instrument in its own host process, waits for that process to produce
   its first real frame, ends that process with SIGKILL, and asserts the exact quarantine reason
   and that the app still answers a command.

It waits on files, results and app state, never for a fixed time. Exit code 0 passes, 77 skips
(no app, no torch, no Metal, no MNIST cache), 1 fails. With CALIPER_REQUIRE_GPU=1 a skip fails.
The script reports its output directory. If --work already exists, it keeps the new receipts in
a unique sibling directory.

usage: m17_demo.py --app <caliper> --mcp <caliper-mcp> --work <dir> [--python <python>]
                   [--instruments <dir>] [--data-dir <mnist cache>] [--root <repository>]
                   [--instrument <id>] [--limit-s <seconds>]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import tomllib
import urllib.request
from contextlib import contextmanager
from pathlib import Path

from mnist_history import HISTORY_STEPS, check_ui_data, kept_source

# Named bounds and parameters from production limits, demo manifests, and existing tests.
SKIP = 77                                 # tests/CMakeLists.txt SKIP_RETURN_CODE 77
SUITE_BUDGET_S = 300.0                    # tests/CMakeLists.txt caliper_class_separation_acceptance TIMEOUT 300
PACKAGED_SUITE_BUDGET_S = 600.0           # tests/CMakeLists.txt caliper_finished_stock_acceptance TIMEOUT 600
SETUP_OFFER_LIMIT_S = 30                  # tests/acceptance/finished_stock.py "setup until offered 30"
SETUP_PYTHON_LIMIT_S = 300                # tests/acceptance/finished_stock.py "setup until done 300"
SETUP_FEATURES_LIMIT_S = 600              # tests/acceptance/finished_stock.py "setup until done 600"
APP_SHUTDOWN_WAIT_S = 20.0                # tests/test_api.cpp p.wait(20000) and finished_stock.py app.wait(20)
MCP_SHUTDOWN_WAIT_S = 10.0                # tests/acceptance/finished_stock.py mcp.p.wait(10) after SIGTERM
KILL_REAP_WAIT_S = 5.0                    # tests/acceptance/class_separation_instrument.py stop_proc after kill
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
UI_DATA_SLOTS = {
    "class_separation": {
        "class_projection": ("logits", "labels"),
        "digit_inspector": ("logits", "labels", "image_top", "image_bot"),
    },
    "stroke_evidence": {"pool_inspector": ("conv1_filters",)},
    "spatial_robustness": {
        "landscape": ("labels", "images_0", "eval_reply"),
        "probe_scores": ("eval_reply",),
    },
}

DEFAULT_INSTRUMENT = "class_separation"  # examples/mnist/demo.toml default_instrument
MNIST_ID = "ai.caliperapp.mnist"
TURN_IDS = ("m17-demo-turn-1", "m17-demo-turn-2")

TITLE_EDITS = {                           # examples/mnist/instruments/<id>/<id>.blueprint.toml
    "class_separation": (
        ("panel", "class_projection", "Class-Axis Projection"),
        ("panel", "digit_inspector", "Test Digit Inspector"),
        ("control", "step_transport", "Training Steps"),
    ),
    "stroke_evidence": (
        ("panel", "draw_pad", "Digit Canvas"),
        ("panel", "conv_layers", "Convolutional Layers"),
        ("panel", "pool_inspector", "MaxPool & Channel Detail"),
    ),
    "spatial_robustness": (
        ("panel", "landscape", "Spatial Robustness"),
        ("panel", "probe_scores", "Scores And Measures"),
        ("control", "step_transport", "Training Steps"),
    ),
}
EXPECTED_UNDO_STEPS = [
    ("panel.patch", 1, "mcp"),            # second agent turn
    ("panel.patch", 2, "mcp"),            # first agent turn
    ("panel.patch", 1, "ui"),             # one hand edit
    ("instrument.open", 1, "ui"),         # opening the copy
    ("instrument.copy", 1, "ui"),         # copying the original
    ("instrument.open", 1, "ui"),         # opening the selected original
]
EXPECTED_SIGKILL_REASON = f"Instrument process exited ({-int(signal.SIGKILL)})."  # src/host/instrument_process/session.mm

META = {
    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
    "io.modelcontextprotocol/clientCapabilities": {},
    "io.modelcontextprotocol/clientInfo": {"name": "m17-demo", "version": "1"},
}
API_LINE = re.compile(r"\[api\] Caliper API on (http://127\.0\.0\.1:\d+/v0) with the session token from ")


class Fail(Exception):
    pass


class Skip(Exception):
    pass


class Budget:
    """One deadline for test work. Cleanup has a separate post-kill wait."""

    def __init__(self, limit_s: float):
        self.limit_s = limit_s
        self.deadline = time.monotonic() + limit_s

    def remaining(self) -> float:
        return max(0.0, self.deadline - time.monotonic())

    def timeout(self, what: str, cap_s: float = math.inf) -> float:
        remaining = self.remaining()
        if remaining <= 0:
            raise Fail(f"{what}: exceeded suite budget ({self.limit_s:g} s)")
        return min(cap_s, remaining)

    @contextmanager
    def rpc_timeout(self, what: str):
        # Bound blocking I/O by the suite deadline. AppClient (mcp/app_client.cpp)
        # and Caliper API (api/api_server.h) set the limits for each operation.
        timeout = self.timeout(what)

        def expired(_signum, _frame):
            raise Fail(f"{what}: exceeded suite budget ({self.limit_s:g} s)")

        previous = signal.signal(signal.SIGALRM, expired)
        try:
            signal.setitimer(signal.ITIMER_REAL, timeout)
            yield timeout
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)

    def until(self, what: str, pred, step: float = POLL_STATE_S):
        while True:
            self.timeout(what)
            val = pred()
            if val:
                return val
            time.sleep(min(step, self.remaining()))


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
        budget.timeout("launch caliper-mcp")
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, env=env)
        self.n = 0

    def request(self, method: str, params: dict, meta: dict | None = None) -> dict:
        self.n += 1
        body = dict(params, _meta=dict(META, **(meta or {})))
        assert self.p.stdin is not None and self.p.stdout is not None
        with self.budget.rpc_timeout(f"caliper-mcp {params.get('name', method)}"):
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
        stop(self.p, self.budget, MCP_SHUTDOWN_WAIT_S)
        self.close_pipes()

    def close_pipes(self) -> None:
        for f in (self.p.stdin, self.p.stdout):
            if f is not None:
                try:
                    f.close()
                except BrokenPipeError:
                    pass


def stop(p: subprocess.Popen, budget: Budget, cap_s: float) -> int:
    if p.poll() is None:
        p.terminate()
        timeout = budget.timeout(f"stop pid {p.pid}", cap_s)
        try:
            p.wait(timeout=timeout)
        except subprocess.TimeoutExpired as e:
            raise Fail(f"pid {p.pid} did not exit within {timeout:g} s of SIGTERM") from e
    return p.returncode


class App:
    """One hidden app instance, with its log, api.json and session token."""

    def __init__(self, a, work: Path, env: dict[str, str], extra_args: list[str], label: str, budget: Budget):
        self.label = label
        self.budget = budget
        self.log_path = work / f"app-{label}.log"
        self.api_file = work / "data" / "api.json"
        # The person's session token, in a file only its owner can read: the
        # app reads it (--api-token-file) and never prints it into the log.
        self.token_file = work / f"api-token-{label}"
        self.token_file.unlink(missing_ok=True)
        self.token = secrets.token_urlsafe(24)
        fd = os.open(self.token_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(self.token + "\n")
        self.instrument_host = Path(a.app).resolve().with_name("caliper-instrument-host")
        budget.timeout(f"launch caliper ({label})")
        self.api_file.unlink(missing_ok=True)
        with self.log_path.open("w", encoding="utf-8") as log:
            self.p = subprocess.Popen([a.app, "--hidden", "--api", "--api-port", "0",
                                       "--api-token-file", str(self.token_file), *extra_args],
                                      env=env, stdout=log, stderr=subprocess.STDOUT, text=True,
                                      start_new_session=True)

    def owns(self, pid: int) -> bool:
        try:
            return pid != self.p.pid and os.getsid(pid) == self.p.pid
        except (ProcessLookupError, PermissionError):
            return False

    def instrument_hosts(self) -> list[int]:
        timeout = self.budget.timeout("list instrument host processes")
        out = subprocess.check_output(["ps", "-ww", "-axo", "pid=,ppid=,command="], text=True, timeout=timeout)
        prefix = f"{self.instrument_host} {self.p.pid} "
        found = []
        for line in out.splitlines():
            fields = line.split(None, 2)
            if len(fields) != 3:
                continue
            pid, ppid, command = fields
            if (int(ppid) == self.p.pid and command.startswith(prefix)
                    and MNIST_ID in command[len(prefix):].split() and self.owns(int(pid))):
                found.append(int(pid))
        return found

    def clean_descendants(self, timeout: float) -> None:
        # The runner creates its own process groups. They stay in the app's private
        # session even if the app exits before it can stop them.
        out = subprocess.check_output(["ps", "-axo", "pid="], text=True, timeout=timeout)
        for value in out.split():
            pid = int(value)
            if self.owns(pid):
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

    def wait_ready(self) -> None:
        def ready():
            if self.p.poll() is not None:
                text = self.log_path.read_text(errors="replace")
                if "no Metal device" in text or "renderer could not start" in text:
                    raise Skip("this machine has no Metal device")
                raise Fail(f"caliper ({self.label}) exited early ({self.p.returncode}): {text[-1200:]}")
            return self.api_file.exists() and API_LINE.search(self.log_path.read_text(errors="replace"))

        m = self.budget.until(f"api.json and session token ({self.label})", ready, POLL_FAST_S)
        renderer = re.search(r"\[renderer\] (\S+)", self.log_path.read_text(errors="replace"))
        if renderer and renderer.group(1).lower() != "metal":
            raise Skip(f"the renderer is {renderer.group(1)}, not Metal")
        log = self.log_path.read_text(errors="replace")
        if f"with the session token from {os.path.abspath(self.token_file)}" not in log:
            raise Fail(f"caliper ({self.label}) does not name its token file {self.token_file}")
        self.base = m.group(1)

    def wait_for_ui(self, marker: Path, what: str) -> None:
        def reached():
            log = self.log_path.read_text(errors="replace")
            if self.p.poll() is not None or "[ui] stopped:" in log:
                raise Fail(f"{what} failed in caliper ({self.label}): {log[-1200:]}")
            return marker.is_file()

        self.budget.until(what, reached, POLL_FAST_S)

    def http_raw(self, method: str, path: str, body=None) -> bytes:
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data, method=method,
                                     headers={"Authorization": f"Bearer {self.token}",
                                              "Content-Type": "application/json"})
        with (self.budget.rpc_timeout(f"caliper ({self.label}) {method} {path}") as timeout,
              urllib.request.urlopen(req, timeout=timeout) as r):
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

    def close(self) -> int:
        if self.p.poll() is not None:
            raise Fail(f"caliper ({self.label}) exited before SIGTERM ({self.p.returncode})")
        code = stop(self.p, self.budget, APP_SHUTDOWN_WAIT_S)
        if code != 0:
            raise Fail(f"caliper ({self.label}) exited with {code} after SIGTERM")
        self.clean_descendants(self.budget.timeout(f"clean up caliper ({self.label}) descendants"))
        # The whole log, to the exit, never holds the session token.
        if self.token in self.log_path.read_text(errors="replace"):
            raise Fail(f"caliper ({self.label}) printed the session token into its log")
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


def check_steps(history: dict, expected: list[tuple], where: str) -> list[tuple]:
    """The MCP turns and hand edit on top of the copy, open, and demo-launch steps."""
    steps = undo_steps(history)
    summary = [(s.get("label"), s.get("count"), s.get("origin")) for s in steps]
    if summary != expected:
        raise Fail(f"{where}: expected the steps {expected}, found {summary}")
    groups = [step.get("group") for step in steps[:len(TURN_IDS)]]
    if not all(groups) or len(set(groups)) != len(TURN_IDS):
        raise Fail(f"{where}: expected distinct MCP turn groups, found {groups}")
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


def piece_pins(doc: dict) -> dict:
    return {p["id"]: p["piece"] for p in doc.get("program", []) if p.get("piece")}


def check_blueprint_state(blueprint: dict, expected_id: str, expected_titles: dict[str, str], where: str) -> None:
    if not blueprint.get("open"):
        raise Fail(f"{where}: expected open blueprint {expected_id}, got closed: {blueprint}")
    if blueprint.get("id") != expected_id:
        raise Fail(f"{where}: expected open blueprint id {expected_id!r}, got {blueprint.get('id')!r}")
    found = titles_from_doc(blueprint.get("json") or {})
    actual = {k: found.get(k) for k in expected_titles}
    if actual != expected_titles:
        raise Fail(f"{where}: expected titles {expected_titles}, got {actual}")


def check_blueprint_file(path: Path, expected_titles: dict[str, str], expected_pins: dict, where: str) -> None:
    if not path.is_file():
        raise Fail(f"{where}: missing blueprint file on disk: {path}")
    parsed = tomllib.loads(path.read_text(encoding="utf-8"))
    found = titles_from_doc(parsed)
    actual = {k: found.get(k) for k in expected_titles}
    if actual != expected_titles:
        raise Fail(f"{where}: disk blueprint {path} expected titles {expected_titles}, got {actual}")
    if piece_pins(parsed) != expected_pins:
        raise Fail(f"{where}: disk blueprint {path} did not keep the original piece references")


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


def check_work_path(work: Path, root: Path, inputs: list[tuple[str, Path]]) -> None:
    for candidate in (work.absolute(), work.resolve()):
        # CTest can put its output below the repository, outside the source inputs.
        if root.is_relative_to(candidate):
            raise Fail(f"--work {work} contains --root {root}")
        for option, path in inputs:
            for protected in (path.absolute(), path.resolve()):
                if candidate.is_relative_to(protected) or protected.is_relative_to(candidate):
                    raise Fail(f"--work {work} overlaps {option} {protected}")


def drive(a) -> dict:
    root = Path(a.root).resolve()
    app_path = Path(a.app).resolve()
    mcp_path = Path(a.mcp).resolve()
    packaged = is_packaged_app(app_path) and not a.python
    runner_python = "" if packaged else (a.python or sys.executable)
    data_path = Path(a.data_dir).expanduser()
    data_dir = data_path.resolve()
    inputs = [
        ("--data-dir", data_path),
        ("--app", Path(a.app)),
        ("--app instrument host", app_path.parent / "caliper-instrument-host"),
        ("--mcp", Path(a.mcp)),
        ("--root Python source", Path(a.root) / "python"),
    ]
    bundle = next((path for path in app_path.parents if path.suffix == ".app"), None)
    if bundle is not None:
        inputs.append(("--app bundle", bundle))
    if runner_python:
        inputs.append(("--python", Path(shutil.which(runner_python) or runner_python)))
    if a.instruments:
        inputs.append(("--instruments", Path(a.instruments)))

    work = Path(a.work).expanduser()
    check_work_path(work, root, inputs)
    # Keep a final symlink in place and allocate beside it if the target is safe.
    work = work.parent.resolve() / work.name if work.is_symlink() else work.resolve()

    for exe in (app_path, mcp_path):
        if not exe.is_file():
            raise Skip(f"{exe} is not built")

    limit_s = a.limit_s if a.limit_s is not None else (PACKAGED_SUITE_BUDGET_S if packaged else SUITE_BUDGET_S)
    budget = Budget(limit_s)
    original_id = a.instrument
    copy_id = f"{original_id}_demo"
    renamed_id = f"{copy_id}_renamed"
    edits = TITLE_EDITS[original_id]
    _, hand_panel, original_title = edits[0]
    original_titles = {id_: title for _, id_, title in edits}
    hand_title = f"{original_title} by Hand"
    hand_titles = dict(original_titles, **{hand_panel: hand_title})
    agent_titles = {id_: f"{title} by Agent" for _, id_, title in edits}
    first_turn_titles = dict(agent_titles, **{hand_panel: hand_title})
    panel_slots = UI_DATA_SLOTS[original_id]
    expected_steps = EXPECTED_UNDO_STEPS.copy()
    if original_id != DEFAULT_INSTRUMENT:
        expected_steps.append(("instrument.open", 1, "ui"))  # the default tab before the selected original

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
                             check=False, env=base_env, capture_output=True, text=True,
                             timeout=budget.timeout("Python preflight"))
        if pre.returncode != 0:
            raise Skip(f"Python runtime module missing: {pre.stderr.strip()[-300:]}")

    if not (data_dir / "MNIST" / "raw").exists():
        raise Skip(f"cached MNIST dataset not found under {data_dir}")

    if not packaged and sys.platform == "darwin":
        gpu = subprocess.run(
            [runner_python, "-c", "import torch; raise SystemExit(0 if torch.backends.mps.is_available() else 3)"],
            check=False, env=base_env, capture_output=True, text=True,
            timeout=budget.timeout("PyTorch MPS preflight"),
        )
        if gpu.returncode == 3:
            raise Skip("PyTorch MPS is unavailable on this machine")
        if gpu.returncode != 0:
            detail = (gpu.stderr.strip() or gpu.stdout.strip())[-300:]
            raise Fail(f"PyTorch MPS probe failed (exit {gpu.returncode}): {detail}")

    try:
        work.mkdir(mode=0o700, parents=True)
    except FileExistsError:
        work = Path(tempfile.mkdtemp(prefix=f"{work.name}-", dir=work.parent))
    print(f"Output directory: {work}", flush=True)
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
    report: dict = {"packaged": packaged, "instrument": original_id, "work": str(work)}
    app: App | None = None
    mcp: Mcp | None = None
    try:
        # 1. Install the real built-in MNIST demo workspace through Caliper App's demo launcher
        #    so .caliper-bundled-files.json protects the read-only originals.
        installed_marker = work / "demo-installed"
        ui_steps: list[str] = []
        if packaged:
            ui_steps += [
                f"setup until offered {budget.timeout('setup offer', SETUP_OFFER_LIMIT_S):g}",
                "setup skip cli",
                "setup install python",
                f"setup until done {budget.timeout('setup Python', SETUP_PYTHON_LIMIT_S):g}",
                "setup install feature examples",
                f"setup until done {budget.timeout('setup examples', SETUP_FEATURES_LIMIT_S):g}",
            ]
        ui_steps += [
            "setup dismiss",
            f"patience {budget.timeout('launch built-in MNIST demo'):g}",
            "click section:demos",
            "click demo:mnist",
            "click demo-launch:mnist",
            "page blueprint",
            f"tab {DEFAULT_INSTRUMENT}",
        ]
        if original_id != DEFAULT_INSTRUMENT:
            ui_steps += [f"tab ready {original_id}", f"click tab:{original_id}", f"tab {original_id}"]
        ui_steps.append(f"touch {installed_marker}")
        app = install_app = App(a, work, dict(env, CALIPER_TEST_BLUEPRINT_UI="; ".join(ui_steps)), [], "install", budget)
        install_app.wait_ready()
        install_app.wait_for_ui(installed_marker, "built-in MNIST demo workspace installed and original displayed")
        bundled_manifest = ws / ".caliper-bundled-files.json"
        if not bundled_manifest.is_file():
            raise Fail(f"demo installer did not write {bundled_manifest}")
        bundled_files = json.loads(bundled_manifest.read_text(encoding="utf-8"))
        bp_rel = f"instruments/{original_id}/{original_id}.blueprint.toml"
        if bp_rel not in bundled_files:
            raise Fail(f"{bp_rel} missing from {bundled_manifest}: {sorted(bundled_files)[:10]}")
        last_demo = (work / "data" / "demos" / "last-demo")
        if not last_demo.is_file() or last_demo.read_text(encoding="utf-8").strip() != "mnist":
            raise Fail(f"last-demo marker missing or wrong: {last_demo}")

        def original_row():
            rows = {i["id"]: i for i in install_app.command("instrument.list", {}).get("instruments", [])}
            return rows.get(original_id)

        orig = budget.until(f"{original_id} listed in installed demo workspace", original_row, POLL_STATE_S)
        if orig.get("origin") != "bundled" or orig.get("read_only") is not True:
            raise Fail(f"expected bundled read-only original for {original_id}, got: {orig}")
        report["original_before_copy"] = {"origin": orig.get("origin"), "read_only": orig.get("read_only")}
        original_blueprint = install_app.command("blueprint.get")
        check_blueprint_state(original_blueprint, original_id, original_titles, "bundled original")
        original_pins = piece_pins(original_blueprint["json"])
        if not original_pins or any(not ref.get("hash") for ref in original_pins.values()):
            raise Fail(f"bundled original {original_id} has missing piece pins: {original_pins}")

        # Confirm that saving directly over the bundled original is refused with instrument.read_only.
        mcp = Mcp([str(mcp_path), "--api-file", str(install_app.api_file)], base_env, budget)
        mcp.request("server/discover", {})
        approve(approvals, "approve instrument.save mcp")
        refused = mcp.call("instrument_save", {"id": original_id, "overwrite": True}, allow_error=True)
        if not refused.get("isError"):
            raise Fail(f"instrument.save unexpectedly overwrote bundled original {original_id}: {refused}")
        refused_code = mcp_error_code(refused)
        if refused_code != "instrument.read_only":
            raise Fail(f"expected instrument.read_only refusing overwrite of {original_id}, got {refused_code!r}: {refused}")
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
        app = None
        if not (ws / "session" / "state.json").is_file():
            raise Fail("no session checkpoint after demo install launch")

        # 2. Open the installed workspace, copy the original, apply one hand edit,
        #    wait for live data in the copy, and apply two agent turns.
        script, results = work / "script-1.jsonl", work / "results-1.jsonl"
        script.write_text("\n".join(json.dumps(line) for line in [
            {"name": "instrument.copy", "args": {"from": original_id, "id": copy_id, "title": f"{orig['title']} Demo"}},
            {"name": "instrument.open", "args": {"id": copy_id}},
            {"name": "panel.patch", "args": {"id": hand_panel, "patch": {"title": hand_title}}},
        ]) + "\n", encoding="utf-8")
        # Workspace switching clears command scripts. Select the installed workspace
        # at launch for the scripted edit. The recovery launch below has no workspace argument.
        app = first = App(a, work, dict(env, CALIPER_COMMAND_SCRIPT=str(script), CALIPER_COMMAND_RESULTS=str(results)),
                          ["--workspace", str(ws)], "first", budget)
        first.wait_ready()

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
        copied_blueprint = first.command("blueprint.get")
        check_blueprint_state(copied_blueprint, copy_id, hand_titles, "after hand edit")
        if piece_pins(copied_blueprint["json"]) != original_pins:
            raise Fail(f"copy {copy_id} did not keep the original piece references")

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

        def panels_ready_now(required=panel_slots) -> bool:
            for pid, slots in required.items():
                pd = mcp.call("panel_data", {"panel": pid}, allow_error=True)
                data = pd.get("data") or {}
                uip = data.get("ui_piece")
                if not isinstance(uip, dict) or uip.get("state") != "ready" or uip.get("error") is not None:
                    return False
                tensors = data.get("tensors") or {}
                if any(not (tensors.get(slot) or {}).get("values") for slot in slots):
                    return False
            return True

        if original_id == DEFAULT_INSTRUMENT:
            probe_steps = 0

            def probe_ready():
                nonlocal probe_steps
                probe_steps = kept_source(mcp, "probe_logits").get("steps", 0)
                return probe_steps >= HISTORY_STEPS

            try:
                budget.until("probe_logits populates StepHistory", probe_ready)
            except Fail as e:
                raise Fail(f"{e}; probe_logits retained {probe_steps} steps, expected at least {HISTORY_STEPS}") from e
            report["probe_steps_before_edits"] = probe_steps
            live_catalog = {entry["id"]: entry for entry in mcp.call("catalog_list", {"kind": "live"})["entries"]}
            for source, shape in PROBE_SHAPES.items():
                if live_catalog.get(source, {}).get("shape") != shape:
                    raise Fail(f"expected live probe source {source} with shape {shape}, got {live_catalog.get(source)}")
        else:
            # Pausing also stops publication of training views. Wait for the selected
            # panel to receive them before it requests fixed-checkpoint evaluations.
            training_slots = ({"pool_inspector": ("conv1_filters",)} if original_id == "stroke_evidence"
                              else {"landscape": ("labels", "images_0")})
            budget.until("first MNIST checkpoint and its training views",
                         lambda: mcp.run_step(run_id) >= 1 and panels_ready_now(training_slots))
            approve(approvals, "approve run.pause mcp")
            mcp.call("run_pause", {"op": "pause", "run": run_id})
            budget.until("MNIST run paused for evaluation", lambda: mcp.runs()[run_id]["state"] == "paused")

        if original_id == "stroke_evidence":
            from finished_stock import stroke_evidence_result

            approve(approvals, "approve state.set mcp")
            mcp.call("state_set", {"id": "stamp_digit", "value": 7})  # same stamp as finished_stock.py
            budget.until("Stroke Evidence copy receives the ink evaluation and its evidence",
                         lambda: stroke_evidence_result(mcp) is not None)

        budget.until(f"{original_id} panels ready with live MNIST data", panels_ready_now)
        check_ui_data(mcp, panel_slots, Fail)
        for pid in panel_slots:
            check_ui_panel_ready(mcp, pid)
        report["live_panels_ready"] = True

        # Follow src/builder/mcp/tests/test_app_e2e.cpp: change turn IDs on one MCP
        # connection with no intervening user command. Without IDs these edits coalesce.
        for turn_id, turn_edits in zip(TURN_IDS, (edits[1:], edits[:1])):
            for kind, id_, _ in turn_edits:
                approve(approvals, f"approve {kind}.patch mcp")
                mcp.call(f"{kind}_patch", {"id": id_, "patch": {"title": agent_titles[id_]}},
                         {"x-codex-turn-metadata": {"turn_id": turn_id}})
        report["before_restart"] = check_steps(mcp.call("history_list", {}), expected_steps, "before the restart")
        for pid in panel_slots:
            check_ui_panel_ready(mcp, pid)
        check_blueprint_state(mcp.call("blueprint_get"), copy_id, agent_titles, "after both agent turns")
        # Undo and Redo require the person's API context. Read each result back on
        # the same MCP connection that sent the edits.
        for move, titles, where in (
            ("history.undo", first_turn_titles, "undo second agent turn"),
            ("history.undo", hand_titles, "undo first agent turn"),
            ("history.redo", first_turn_titles, "redo first agent turn"),
            ("history.redo", agent_titles, "redo second agent turn"),
        ):
            history_move(first, approvals, move, budget)
            check_blueprint_state(mcp.call("blueprint_get"), copy_id, titles, where)
        listed_before = {i["id"]: i for i in mcp.call("instrument_list", {}).get("instruments", [])}
        if not listed_before.get(copy_id, {}).get("dirty"):
            raise Fail(f"the copy is not unsaved before the restart: {listed_before.get(copy_id)}")
        report["run_step_before_restart"] = mcp.run_step(run_id)
        mcp.close()
        mcp = None
        report["first_exit"] = first.close()
        app = None
        if not (ws / "session" / "state.json").is_file():
            raise Fail("no session checkpoint after SIGTERM")

        # 3. Restart again with no CALIPER_WORKSPACE: Caliper App automatically recovers the last demo
        #    workspace, its unsaved copy, and all undo steps. Pass --instruments for C++ MNIST host check.
        extra = ["--instruments", a.instruments] if a.instruments else []
        recovered_marker = work / "copy-recovered"
        recovery_ui = "; ".join([
            f"patience {budget.timeout('recover the unsaved copy'):g}",
            "page blueprint", f"tab {copy_id}", f"tab marks {copy_id} unsaved", f"touch {recovered_marker}",
        ])
        app = second = App(a, work, dict(env, CALIPER_TEST_BLUEPRINT_UI=recovery_ui), extra, "second", budget)
        second.wait_ready()
        second.wait_for_ui(recovered_marker, "recovered blueprint page, selected copy tab and unsaved mark")
        report["recovered_ui"] = True
        history = budget.until(
            "the restored history",
            lambda: (lambda h: h if undo_steps(h) else None)(second.command("history.list", {})),
            POLL_STATE_S,
        )
        report["after_restart"] = check_steps(history, expected_steps, "after the restart")
        listed_after = {i["id"]: i for i in second.command("instrument.list", {})["instruments"]}
        original = listed_after.get(original_id, {})
        if original.get("origin") != "bundled" or original.get("read_only") is not True:
            raise Fail(f"bundled original metadata lost after restart: {original}")
        copy = listed_after.get(copy_id)
        if copy is None:
            raise Fail(f"the copy is missing after the restart: {sorted(listed_after)}")
        report["dirty_after_restart_before_open"] = bool(copy.get("dirty"))
        if not copy.get("dirty"):
            raise Fail(f"the restored copy is not unsaved after restart: {copy}")

        # 4. Undo and redo through every boundary, asserting exact panel and control titles by ID.
        recovered_blueprint = second.command("blueprint.get")
        check_blueprint_state(recovered_blueprint, copy_id, agent_titles, "recovered before undo")
        if piece_pins(recovered_blueprint["json"]) != original_pins:
            raise Fail(f"recovered copy {copy_id} did not keep the original piece references")

        for titles, where in (
            (first_turn_titles, "after undo of restored second agent turn"),
            (hand_titles, "after undo of restored first agent turn"),
            (original_titles, "after undo of restored hand edit"),
        ):
            history_move(second, approvals, "history.undo", budget)
            check_blueprint_state(second.command("blueprint.get"), copy_id, titles, where)

        undone = 3
        while second.command("history.list", {}).get("can_undo"):
            history_move(second, approvals, "history.undo", budget)
            undone += 1
            if undone > len(expected_steps):
                raise Fail(f"undo exceeded expected {len(expected_steps)} steps")
        at_start = second.command("blueprint.get", {})
        if undone != len(expected_steps) or at_start.get("open"):
            raise Fail(f"undo reached {undone} steps with blueprint state {at_start}")

        redone = 0
        while second.command("history.list", {}).get("can_redo"):
            history_move(second, approvals, "history.redo", budget)
            redone += 1
            if redone > len(expected_steps):
                raise Fail(f"redo exceeded expected {len(expected_steps)} steps")
            if redone == len(expected_steps) - 3:
                check_blueprint_state(second.command("blueprint.get", {}), copy_id, original_titles,
                                      "after redo to opened copy")
            elif redone == len(expected_steps) - 2:
                check_blueprint_state(second.command("blueprint.get", {}), copy_id, hand_titles,
                                      "after redo to hand edit")
            elif redone == len(expected_steps) - 1:
                check_blueprint_state(second.command("blueprint.get", {}), copy_id, first_turn_titles,
                                      "after redo to first agent turn")
            elif redone == len(expected_steps):
                check_blueprint_state(second.command("blueprint.get", {}), copy_id, agent_titles,
                                      "after redo to second agent turn")
        if redone != len(expected_steps):
            raise Fail(f"expected {len(expected_steps)} redo steps, got {redone}")
        report["undo_redo"] = [undone, redone]

        def catalog_state() -> tuple[dict[str, dict], set[str]]:
            res = second.command("instrument.list", {"include_occupied": True})
            rows = {i["id"]: i for i in res.get("instruments", [])}
            occupied = set(res.get("occupied_ids") or [])
            return rows, occupied

        # Save, rename, and remove: check catalog rows, occupied_ids, and blueprint files on disk.
        approved(
            second, approvals, "instrument.save", {"id": copy_id, "overwrite": True},
            lambda: (lambda rows: copy_id in rows and not rows[copy_id].get("dirty"))(catalog_state()[0]),
            budget,
        )
        copy_dir = ws / "instruments" / copy_id
        copy_bp = copy_dir / f"{copy_id}.blueprint.toml"
        check_blueprint_file(copy_bp, agent_titles, original_pins, "after instrument.save")

        approved(
            second, approvals, "instrument.rename", {"id": copy_id, "to": renamed_id},
            lambda: (lambda s: renamed_id in s[0] and copy_id not in s[0]
                     and renamed_id in s[1] and copy_id not in s[1])(catalog_state()),
            budget,
        )
        renamed_dir = ws / "instruments" / renamed_id
        renamed_bp = renamed_dir / f"{renamed_id}.blueprint.toml"
        check_blueprint_file(renamed_bp, agent_titles, original_pins, "after instrument.rename")
        if copy_dir.exists():
            raise Fail(f"old instrument folder still exists after rename: {copy_dir}")

        approved(
            second, approvals, "instrument.remove", {"id": renamed_id},
            lambda: (lambda s: not ({copy_id, renamed_id} & set(s[0]))
                     and not ({copy_id, renamed_id} & s[1]))(catalog_state()),
            budget,
        )
        if copy_dir.exists() or renamed_dir.exists():
            raise Fail(f"removed instrument files still exist on disk: copy={copy_dir.exists()} renamed={renamed_dir.exists()}")
        rows_final, occupied_final = catalog_state()
        if original_id not in rows_final or rows_final[original_id].get("origin") != "bundled":
            raise Fail(f"bundled original missing after copy removal: {rows_final.get(original_id)}")
        if sha256_file(ws / bp_rel) != bundled_files[bp_rel]:
            raise Fail(f"bundled original {bp_rel} changed on disk after the copy was saved, renamed and removed")
        if {copy_id, renamed_id} & occupied_final:
            raise Fail(f"removed IDs still occupied: {sorted(occupied_final)}")
        report["disk_and_occupied_verified"] = True
        report["piece_pins_verified"] = True

        # 5. The C++ MNIST instrument in its own host process: wait for its first real frame
        #    (!entry.process->waiting(), confirmed via launch reply and capture.png) before SIGKILL,
        #    and assert the exact exit reason for SIGKILL.
        if MNIST_ID not in second.instruments():
            raise Skip(f"{MNIST_ID} is not built (give --instruments)")
        launch_reply = second.http("POST", f"/instruments/{MNIST_ID}/launch")
        hosts = budget.until(
            "the C++ MNIST instrument host process",
            second.instrument_hosts,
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
        if host_pid not in second.instrument_hosts():
            raise Fail(f"{MNIST_ID} host pid {host_pid} is no longer the app's instrument host")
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
        if second.owns(host_pid):
            raise Fail(f"{MNIST_ID} host pid {host_pid} remained after quarantine")
        second.command("history.list", {})
        report["second_exit"] = second.close()
        app = None
        return report
    finally:
        pending_error = sys.exception()
        children_to_reap = [child.p for child in (mcp, app) if child is not None]
        try:
            try:
                for process in children_to_reap:
                    process.kill()
                if app is not None:
                    app.clean_descendants(KILL_REAP_WAIT_S)
            finally:
                if mcp is not None:
                    mcp.close_pipes()
                for process in children_to_reap:
                    process.wait(timeout=KILL_REAP_WAIT_S)
        except (OSError, subprocess.SubprocessError) as e:
            if pending_error is None:
                raise Fail(f"child cleanup failed: {e}") from e
            print(f"Child cleanup failed: {e}", file=sys.stderr)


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
    ap.add_argument("--instrument", choices=TITLE_EDITS, default=DEFAULT_INSTRUMENT)
    ap.add_argument("--limit-s", type=float, default=None)
    a = ap.parse_args()
    if a.limit_s is not None and (not math.isfinite(a.limit_s) or a.limit_s <= 0):
        ap.error("--limit-s must be positive and finite")
    try:
        report = drive(a)
    except Skip as e:
        if os.environ.get("CALIPER_REQUIRE_GPU") == "1":
            print(f"caliper_m17_demo_acceptance FAILED: {e}", file=sys.stderr, flush=True)
            return 1
        print(f"caliper_m17_demo_acceptance skipped: {e}", flush=True)
        return SKIP
    except (Fail, subprocess.TimeoutExpired) as e:
        print(f"FAIL: {e}")
        return 1
    print("PASS " + json.dumps(report), flush=True)
    print("caliper_m17_demo_acceptance passed", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
