#!/usr/bin/env python3
"""The M17 demo script: saved instruments, undo history, session recovery and the instrument process.

It runs without a person in the hidden app, on the real built-in MNIST demo and its MNIST run:

1. It copies Grand Tour, opens the copy, applies one hand edit (origin ui, through the command
   script) and one agent turn of three edits (origin mcp, one turn id), and asserts two undo steps
   for the edits, on top of the steps of the copy and its open.
2. It stops the app with SIGTERM, starts it again on the same workspace, and asserts the unsaved
   copy and both undo steps.
3. It runs undo and redo to both ends, then saves, renames and removes the copy.
4. It opens the C++ MNIST instrument in its own host process, ends that process with SIGKILL, and
   asserts that the app reports the fault and still answers a command.

It waits on files, results and app state, never for a fixed time. Exit code 0 passes, 77 skips
(no app, no torch, no Metal, no MNIST cache), 1 fails. With CALIPER_REQUIRE_GPU=1 a skip fails.

usage: m17_demo.py --app <caliper> --mcp <caliper-mcp> --python <python> --work <dir>
                   [--instruments <dir>] [--data-dir <mnist cache>] [--root <repository>]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

SKIP = 77
COPY_ID = "grand_tour_demo"
RENAMED_ID = "grand_tour_demo_renamed"
MNIST_ID = "ai.caliperapp.mnist"
TURN_ID = "m17-demo-turn-1"
HAND_TITLE = "Class Projection by Hand"
AGENT_EDITS = [
    ("panel_patch", {"id": "digit_inspector", "patch": {"title": "Digit Inspector by Agent"}}),
    ("control_patch", {"id": "step_transport", "patch": {"title": "Step by Agent"}}),
    ("panel_patch", {"id": "class_projection", "patch": {"title": "Class Projection by Agent"}}),
]
META = {"io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientCapabilities": {},
        "io.modelcontextprotocol/clientInfo": {"name": "m17-demo", "version": "1"}}
API_LINE = re.compile(r"\[api\] Caliper API on (http://127\.0\.0\.1:\d+/v0) with the session token (\S+)")


class Fail(Exception):
    pass


class Skip(Exception):
    pass


def until(what, pred, limit=90.0, step=0.1):
    end = time.monotonic() + limit
    while True:
        val = pred()
        if val:
            return val
        if time.monotonic() > end:
            raise Fail(f"{what}: timed out after {limit:.0f} s")
        time.sleep(step)


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def children(ppid, name):
    out = subprocess.run(["ps", "-axo", "pid=,ppid=,command="], capture_output=True, text=True).stdout
    found = []
    for line in out.splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3 and parts[1] == str(ppid) and name in parts[2]:
            found.append(int(parts[0]))
    return found


def script_pids(script):
    out = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True).stdout
    return {int(l.split(None, 1)[0]) for l in out.splitlines() if str(script) in l and l.strip()[:1].isdigit()}


class Mcp:
    def __init__(self, argv, env):
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, env=env)
        self.n = 0

    def request(self, method, params, meta=None):
        self.n += 1
        body = dict(params, _meta=dict(META, **(meta or {})))
        self.p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": self.n, "method": method, "params": body}) + "\n")
        self.p.stdin.flush()
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise Fail("caliper-mcp closed its output")
            msg = json.loads(line)
            if msg.get("id") == self.n and "method" not in msg:
                return msg

    def call(self, tool, arguments, meta=None, *, allow_error=False):
        r = self.request("tools/call", {"name": tool, "arguments": arguments}, meta)
        res = r.get("result")
        if res is None or res.get("isError"):
            if allow_error:
                return None
            raise Fail(f"{tool}: {json.dumps(r)[:900]}")
        return res.get("structuredContent", {})

    def run_step(self, run_id):
        """The run's step, or -1 while it starts and has no open stream."""
        state = self.call("run_state", {"run": run_id}, allow_error=True)
        return -1 if state is None else int(state.get("step") or 0)

    def close(self):
        for f in (self.p.stdin, self.p.stdout):
            try:
                f.close()
            except Exception:
                pass
        stop(self.p)


def stop(p, sig=signal.SIGTERM, wait_s=20.0):
    """Stops a child by its pid: the signal, then SIGKILL after the wait. Returns its exit code."""
    if p is None:
        return None
    if p.poll() is None:
        p.send_signal(sig)
        try:
            p.wait(timeout=wait_s)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait(timeout=5)
            raise Fail(f"pid {p.pid} did not end within {wait_s:.0f} s of signal {int(sig)}")
    return p.returncode


class App:
    """One hidden app on the demo workspace, with its log, api.json and session token."""

    def __init__(self, a, work, env, extra_args, label):
        self.work = work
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
                raise Fail(f"caliper exited early ({self.p.returncode}): {text[-1200:]}")
            return self.api_file.exists() and API_LINE.search(self.log_path.read_text(errors="replace"))

        m = until("api.json and the session token", ready, 90.0, 0.05)
        renderer = re.search(r"\[renderer\] (\S+)", self.log_path.read_text(errors="replace"))
        if renderer and renderer.group(1).lower() != "metal":
            raise Skip(f"renderer is {renderer.group(1)}, not Metal")
        self.base, self.token = m.group(1), m.group(2)

    def http(self, method, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data, method=method,
                                     headers={"Authorization": f"Bearer {self.token}",
                                              "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode() or "{}")

    def command(self, name, args=None, *, ok=True):
        env = self.http("POST", f"/commands/{name}", args or {})
        if ok and not env.get("ok"):
            raise Fail(f"{name}: {json.dumps(env)[:900]}")
        return env.get("result", {}) if env.get("ok") else env

    def instruments(self):
        return {i["id"]: i for i in self.http("GET", "/instruments").get("instruments", [])}

    def close(self):
        code = stop(self.p)
        self.log.close()
        return code


def approve(approvals, *lines):
    with open(approvals, "a", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")


def undo_steps(history):
    return history.get("undo") or []


def approved(app, approvals, name, args, done):
    """One command from origin api. A command that deletes or writes a saved instrument waits for
    the person's approval: the approvals file gives it, and done() then shows the effect."""
    env = app.http("POST", f"/commands/{name}", args)
    if env.get("ok"):
        return
    if env.get("error", {}).get("code") != "command.needs_approval":
        raise Fail(f"{name}: {json.dumps(env)[:900]}")
    approve(approvals, f"approve {name} api")
    until(f"{name} after its approval", done, 30.0, 0.1)


def history_move(app, approvals, name):
    """One history.undo or history.redo, which changes the number of undo steps."""
    before = len(undo_steps(app.command("history.list", {"limit": 50})))
    approved(app, approvals, name, {},
             lambda: len(undo_steps(app.command("history.list", {"limit": 50}))) != before)


def check_two_steps(history, where):
    """The two edit steps on top of the copy's own steps: the agent turn of three edits (origin
    mcp), then the hand edit (origin ui), then instrument.open and instrument.copy."""
    steps = undo_steps(history)
    summary = [(s.get("label"), s.get("count"), s.get("origin")) for s in steps]
    want = [("panel.patch", 3, "mcp"), ("panel.patch", 1, "ui"), ("instrument.open", 1, "ui"),
            ("instrument.copy", 1, "ui")]
    if summary != want:
        raise Fail(f"{where}: expected the steps {want}, found {summary}")
    return summary


def titles(blueprint):
    """The titles of the open blueprint's panels and controls, from blueprint.get's canonical JSON."""
    doc = blueprint.get("json") or {}
    found = set()
    for key in ("panel", "control"):
        items = doc.get(key) or []
        if isinstance(items, dict):
            items = [dict(v, id=k) for k, v in items.items() if isinstance(v, dict)]
        found.update(i.get("title") for i in items if isinstance(i, dict))
    return found


def drive(a):
    root = Path(a.root).resolve()
    example = root / "examples" / "mnist"
    for exe in (a.app, a.mcp):
        if not exe or not Path(exe).is_file():
            raise Skip(f"{exe} is not built")
    base_env = {k: v for k, v in os.environ.items()
                if k not in ("CALIPER_API", "CALIPER_AUTOLAUNCH", "CALIPER_EXIT_AFTER", "CALIPER_INSTRUMENT_PATH",
                             "CALIPER_COMMAND_SCRIPT", "CALIPER_COMMAND_RESULTS", "CALIPER_INSTRUMENT_PROCESS")
                and not k.startswith("CALIPER_RUN_")}
    base_env["PYTHONPATH"] = str(root / "python") + os.pathsep + base_env.get("PYTHONPATH", "")
    pre = subprocess.run([a.python, "-c", "import torch, torchvision, caliper, caliper._netio, caliper._producer"],
                         env=base_env, capture_output=True, text=True)
    if pre.returncode != 0:
        raise Skip(f"Python runtime module missing: {pre.stderr.strip()[-300:]}")
    data_dir = Path(a.data_dir).expanduser().resolve()
    if not (data_dir / "MNIST" / "raw").exists():
        raise Skip(f"cached MNIST dataset not found under {data_dir}")

    work = Path(a.work).resolve()
    if work.exists():
        shutil.rmtree(work)
    ws = work / "workspace"
    for d in (work / "data", work / "user", ws):
        d.mkdir(parents=True)
    shutil.copy2(example / "demo.toml", ws / "demo.toml")
    shutil.copy2(example / "mnist.py", ws / "mnist.py")
    shutil.copytree(example / "instruments", ws / "instruments")
    shutil.copytree(example / "pieces", ws / "pieces")
    approvals = work / "approvals.txt"
    approvals.write_text("", encoding="utf-8")
    env = dict(base_env, CALIPER_AGENT_OFFLINE="1", CALIPER_HIDDEN="1", CALIPER_DATA_DIR=str(work / "data"),
               CALIPER_USER_INSTRUMENTS_DIR=str(work / "user"), CALIPER_WINDOW_SIZE="1440x900",
               CALIPER_WORKSPACE=str(ws), CALIPER_RUN_PYTHON=a.python, CALIPER_MNIST_DATA_DIR=str(data_dir),
               CALIPER_TEST_APPROVALS=str(approvals))
    report = {}
    apps, mcp = [], None
    try:
        # 1. The copy, the hand edit from the command script, the MNIST run and the agent turn.
        script, results = work / "script-1.jsonl", work / "results-1.jsonl"
        script.write_text("\n".join(json.dumps(line) for line in [
            {"name": "instrument.copy", "args": {"from": "grand_tour", "id": COPY_ID, "title": "Grand Tour Demo"}},
            {"name": "instrument.open", "args": {"id": COPY_ID}},
            {"name": "panel.patch", "args": {"id": "class_projection", "patch": {"title": HAND_TITLE}}},
        ]) + "\n", encoding="utf-8")
        first = App(a, work, dict(env, CALIPER_COMMAND_SCRIPT=str(script), CALIPER_COMMAND_RESULTS=str(results)),
                    [], "first")
        apps.append(first)

        def script_done():
            if not results.exists():
                return None
            lines = [json.loads(l) for l in results.read_text().splitlines() if l.strip()]
            return lines if lines and lines[-1].get("done") else None

        lines = until("the command script", script_done, 120.0)
        if lines[-1].get("failed"):
            raise Fail(f"command script failed: {lines}")
        mcp = Mcp([a.mcp, "--api-file", str(first.api_file)], base_env)
        mcp.request("server/discover", {})
        approve(approvals, "approve run.start mcp")
        run = mcp.call("run_start", {"script": "mnist.py", "args": [
            "--mode", "app", "--lr", "0.1", "--probe-every", "2", "--seed", "1", "--pace", "0.025",
            "--data-dir", str(data_dir)]})
        run_id = run["run"]["id"]
        until("MNIST run training", lambda: mcp.run_step(run_id) >= 20, 120.0, 0.25)
        for tool, args in AGENT_EDITS:
            approve(approvals, f"approve {tool.replace('_', '.', 1)} mcp")
            mcp.call(tool, args, {"x-codex-turn-metadata": {"turn_id": TURN_ID}})
        report["before_restart"] = check_two_steps(mcp.call("history_list", {"limit": 20}), "before the restart")
        listed = {i["id"]: i for i in mcp.call("instrument_list", {}).get("instruments", [])}
        if not listed.get(COPY_ID, {}).get("dirty"):
            raise Fail(f"the copy is not unsaved before the restart: {listed.get(COPY_ID)}")
        report["run_step_before_restart"] = mcp.run_step(run_id)
        mcp.close()
        mcp = None
        report["first_exit"] = first.close()
        for pid in script_pids(ws / "mnist.py"):
            os.kill(pid, signal.SIGKILL)
        if not (ws / "session" / "state.json").is_file():
            raise Fail("no session checkpoint after SIGTERM")

        # 2. The restart on the same workspace, with the C++ instrument in its own process.
        extra = ["--instruments", a.instruments] if a.instruments else []
        second = App(a, work, dict(env, CALIPER_INSTRUMENT_PROCESS="1"), extra, "second")
        apps.append(second)
        history = until("the restored history",
                        lambda: (lambda h: h if undo_steps(h) else None)(second.command("history.list", {"limit": 20})),
                        60.0, 0.2)
        report["after_restart"] = check_two_steps(history, "after the restart")
        listed = second.command("instrument.list", {})["instruments"]
        copy = next((i for i in listed if i["id"] == COPY_ID), None)
        if copy is None:
            raise Fail(f"the copy is missing after the restart: {[i['id'] for i in listed]}")
        report["dirty_after_restart_before_open"] = bool(copy.get("dirty"))
        if not copy.get("dirty"):
            second.command("instrument.open", {"id": COPY_ID})
            copy = next(i for i in second.command("instrument.list", {})["instruments"] if i["id"] == COPY_ID)
            if not copy.get("dirty"):
                raise Fail(f"the restored copy is not unsaved: {copy}")

        # 3. Undo and redo to both ends, then save, rename and remove.
        undone = 0
        while second.command("history.list", {"limit": 20}).get("can_undo"):
            history_move(second, approvals, "history.undo")
            undone += 1
            if undone > 10:
                raise Fail("undo did not reach the start")
        if HAND_TITLE in titles(second.command("blueprint.get", {})):
            raise Fail("the hand edit stays after undo to the start")
        redone = 0
        while second.command("history.list", {"limit": 20}).get("can_redo"):
            history_move(second, approvals, "history.redo")
            redone += 1
            if redone > 10:
                raise Fail("redo did not reach the end")
        shown = titles(second.command("blueprint.get", {}))
        want = {"Digit Inspector by Agent", "Step by Agent", "Class Projection by Agent"}
        if undone != 4 or redone != 4 or not want <= shown:
            raise Fail(f"undo {undone} and redo {redone} steps, titles after redo {sorted(t for t in shown if t)}")
        report["undo_redo"] = [undone, redone]
        def listed():
            return {i["id"]: i for i in second.command("instrument.list", {"include_occupied": True})["instruments"]}

        approved(second, approvals, "instrument.save", {"id": COPY_ID, "overwrite": True},
                 lambda: COPY_ID in listed() and not listed()[COPY_ID].get("dirty"))
        approved(second, approvals, "instrument.rename", {"id": COPY_ID, "to": RENAMED_ID},
                 lambda: RENAMED_ID in listed() and COPY_ID not in listed())
        approved(second, approvals, "instrument.remove", {"id": RENAMED_ID},
                 lambda: not ({COPY_ID, RENAMED_ID} & set(listed())))

        # 4. The C++ MNIST instrument in its own process, ended from outside.
        if MNIST_ID not in second.instruments():
            raise Skip(f"{MNIST_ID} is not built (give --instruments)")
        second.http("POST", f"/instruments/{MNIST_ID}/launch")
        until("C++ MNIST active", lambda: second.instruments().get(MNIST_ID, {}).get("status") == "ACTIVE", 90.0, 0.2)
        hosts = until("the instrument host process", lambda: children(second.p.pid, "caliper-instrument-host"), 30.0)
        report["host_pids"] = hosts
        for pid in hosts:
            os.kill(pid, signal.SIGKILL)
        status = until("the process fault", lambda: (lambda i: i if i.get("status") == "QUARANTINED" else None)(
            second.instruments().get(MNIST_ID, {})), 30.0, 0.2)
        report["fault"] = status.get("reason")
        if second.command("history.list", {"limit": 1}) is None or any(alive(pid) for pid in hosts):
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


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--app", required=True)
    ap.add_argument("--mcp", required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--work", required=True)
    ap.add_argument("--instruments", default="")
    ap.add_argument("--data-dir", default=os.environ.get("CALIPER_MNIST_DATA_DIR",
                                                         str(Path.home() / ".cache" / "caliper" / "mnist")))
    ap.add_argument("--root", default=str(here.parents[1]))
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
