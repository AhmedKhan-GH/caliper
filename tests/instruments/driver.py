#!/usr/bin/env python3
"""The driver of the instrument acceptance test and the instrument check.

It starts python/caliper/examples/mnist.py in app mode, starts the hidden app on the script's stream link and caliper-mcp
as a child over stdio, and sends tests/instruments/transcript.jsonl through the MCP tools. It waits on the
script's output, on events and on published state, never for a fixed time. Without a window and
without the network. Exit code 0 passes, 77 skips (no app, no Torch, no desktop GPU), 1 fails.

usage: driver.py --app <caliper> --mcp <caliper-mcp> --python <python> --work <dir>
                 [--capture-dir <dir>] [--transcript <file>]
"""
import argparse
import base64
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SKIP = 77
_spec = importlib.util.spec_from_file_location("gpu_programs_driver", HERE.parent / "gpu_programs" / "driver.py")
gp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gp)
Fail, Skip = gp.Fail, gp.Skip

META = {"io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientCapabilities": {},
        "io.modelcontextprotocol/clientInfo": {"name": "instrument-check", "version": "1"}}
# The decisions the person gives at the cards, through the app's test seam.
APPROVALS = ["approve blueprint.new mcp", "approve panel.create mcp", "approve control.create mcp",
             "approve run.set_param mcp"]
# The scripted input of the hidden app (the steps of CALIPER_TEST_UI, read only with --hidden): it
# waits until the blueprint page shows the panel "world", then until a call of events.wait for picks is
# held, and only then clicks on the largest module box (fc1, index 4 of 6) in the upper center of the
# fitted stack. The pick thus answers a held call.
UI_SCRIPT = "panel world; held pick; pick_panel world 0.5 0.27"


class Mcp:
    def __init__(self, argv, env):
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, env=env)
        self.n = 0

    def request(self, method, params):
        self.n += 1
        params = dict(params, _meta=META)
        self.p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": self.n, "method": method, "params": params}) + "\n")
        self.p.stdin.flush()
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise Fail("caliper-mcp closed its output")
            m = json.loads(line)
            if m.get("id") == self.n and "method" not in m:
                return m

    def call(self, tool, arguments):
        r = self.request("tools/call", {"name": tool, "arguments": arguments})
        if "result" not in r:
            raise Fail(f"{tool}: {r}")
        return r["result"]


def matches(event, want):
    return all(event.get(k) == v for k, v in want.items())


def run(a):
    work = Path(a.work).resolve()
    if work.exists():
        subprocess.run(["rm", "-rf", str(work)], check=True)
    (work / "data").mkdir(parents=True)
    (work / "user").mkdir()
    mnist_data = Path(
        os.environ.get("CALIPER_MNIST_DATA_DIR", str(Path.home() / ".cache" / "caliper" / "mnist"))
    ).expanduser()
    env = {k: v for k, v in os.environ.items()
           if k not in ("CALIPER_API", "CALIPER_AUTOLAUNCH", "CALIPER_EXIT_AFTER", "CALIPER_INSTRUMENT_PATH")}
    env.update({"CALIPER_AGENT_OFFLINE": "1", "CALIPER_HIDDEN": "1", "CALIPER_DATA_DIR": str(work / "data"),
                "CALIPER_USER_INSTRUMENTS_DIR": str(work / "user"), "CALIPER_WINDOW_SIZE": "1280x800",
                "CALIPER_MNIST_DATA_DIR": str(mnist_data),
                "PYTHONPATH": str(ROOT / "python") + os.pathsep + env.get("PYTHONPATH", "")})
    for exe in (a.app, a.mcp):
        if not exe or not Path(exe).exists():
            raise Skip(f"{exe or 'a program'} is not built")
    pre = subprocess.run([a.python, "-c", "import torch, torchvision, caliper, caliper._netio"], env=env,
                         capture_output=True, text=True)
    if pre.returncode != 0:
        raise Skip("torch, torchvision or the native network sender is missing")
    gp.check_gpu(a.python, env, Skip, Fail, missing="this machine has no Metal device for torch")
    decisions = work / "approvals.txt"
    decisions.write_text("\n".join(APPROVALS) + "\n")
    steps = [json.loads(l) for l in Path(a.transcript).read_text().splitlines() if l.strip()]
    procs = []
    result = {}
    try:
        train_script = ROOT / "python" / "caliper" / "examples" / "mnist.py"
        script = subprocess.Popen(
            [a.python, "-u", str(train_script), "--mode", "app", "--print-lr",
             "--device", gp.GPU, "--probe-every", "50", "--data-dir", str(mnist_data)],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        procs.append(script)
        sout = gp.Lines(script.stdout, work / "script.log", ("stream ",))
        link = sout.wait_for(r"^stream .* or open (https?://\S+)$", "MNIST published its stream link").group(1)

        app_env = dict(env, CALIPER_TEST_APPROVALS=str(decisions), CALIPER_TEST_UI=UI_SCRIPT)
        app = subprocess.Popen([a.app, "--hidden", "--url", link, "--api", "--api-port", "0"], env=app_env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        procs.append(app)
        aout = gp.app_ready(app, work)
        initial = sout.wait_for(r"^lr \S+ step (\d+)$", "MNIST reported its initial learning rate")
        initial_step = int(initial.group(1))
        mcp = Mcp([a.mcp, "--api-file", str(work / "data" / "api.json")], env)
        procs.append(mcp.p)
        mcp.request("server/discover", {})
        cursor = 0
        for s in steps:
            name = s["step"]
            if "capture" in s:
                aout.wait_for(r"^\[ui\] panel world draws its scene$", "the world panel drew its scene",
                              refused="[ui] stopped")
                r = mcp.call("capture_frame", {})
                if r.get("isError"):
                    raise Fail(f"{name}: capture_frame failed: {r}")
                img = next(c for c in r["content"] if c["type"] == "image")
                if a.capture_dir:
                    Path(a.capture_dir).mkdir(parents=True, exist_ok=True)
                    out = Path(a.capture_dir) / (s["capture"] + ".png")
                    out.write_bytes(base64.b64decode(img["data"]))
                    result["capture"] = str(out)
                continue
            if "script_prints" in s:
                want = s["script_prints"]["lr"]
                m = sout.wait_for(rf"^lr {want:g} step (\d+)$", "MNIST reported the changed learning rate")
                changed_step = int(m.group(1))
                if changed_step <= initial_step:
                    raise Fail(f"the changed learning rate appeared at step {changed_step}, before the run advanced")
                result["lr_at_next_step"] = want
                result["lr_step"] = changed_step
                continue
            args = dict(s.get("arguments", {}))
            if s["tool"] == "events_wait" and "cursor" not in args:
                args["cursor"] = cursor
            if "approve" in s:
                pass   # the decision line is already in the decisions file, read when the card waits
            r = mcp.call(s["tool"], args)
            if r.get("isError"):
                raise Fail(f"{name}: {s['tool']} answered an error: {json.dumps(r)[:600]}")
            body = r.get("structuredContent", {})
            for k, v in s.get("expect", {}).items():
                if body.get(k) != v:
                    raise Fail(f"{name}: {k} is {body.get(k)!r}, expected {v!r}")
            result.setdefault("ok_steps", []).append(name)
            if s["tool"] == "events_wait":
                while True:
                    cursor = body["cursor"]
                    found = next((e for e in body["events"] if matches(e, s["until"])), None)
                    if found:
                        break
                    if s["until"].get("kind") == "pick" and body["events"]:
                        raise Fail(f"{name}: the UI pick did not match {s['until']}: {body['events']}")
                    if app.poll() is not None or script.poll() is not None:
                        raise Fail(f"{name}: Caliper or MNIST ended before the event")
                    if any(line.startswith("[ui] stopped") for line in aout.lines):
                        raise Fail(f"{name}: the UI script stopped. See app.log.")
                    args["cursor"] = cursor
                    reply = mcp.call("events_wait", args)
                    if reply.get("isError"):
                        raise Fail(f"{name}: events_wait answered an error: {json.dumps(reply)[:600]}")
                    body = reply["structuredContent"]
                result[name] = found
        if "pick" not in result:
            raise Fail("the transcript gave no pick event")
        for k in ("panel", "entity", "primitive", "index", "row_id", "position"):
            if k not in result["pick"]:
                raise Fail(f"the pick event lacks {k}: {result['pick']}")
        if not isinstance(result["pick"]["index"], int):
            raise Fail(f"the pick event has no item index: {result['pick']}")
        aout.wait_for(r"^\[ui\] pick_panel world ", "the UI logged the pick", refused="[ui] stopped")
        held = next((i for i, l in enumerate(aout.lines) if "[ui] events.wait is held for pick" in l), None)
        picked = next((i for i, l in enumerate(aout.lines) if "[ui] pick_panel world" in l), None)
        result["ui_log"] = [l for l in aout.lines if l.startswith("[ui]")]
        if held is None or picked is None or picked < held:
            raise Fail(f"events.wait was not held before the pick: {result['ui_log']}")
        return result
    finally:
        for p in reversed(procs):
            if isinstance(p, subprocess.Popen):
                try:
                    if p.stdin:
                        p.stdin.close()
                except OSError:
                    pass
                gp.stop(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--app")
    ap.add_argument("--mcp")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--work", required=True)
    ap.add_argument("--capture-dir")
    ap.add_argument("--transcript", default=str(HERE / "transcript.jsonl"))
    a = ap.parse_args()
    try:
        res = run(a)
    except Skip as e:
        print(f"caliper_instrument_acceptance skipped: {e}")
        return 1 if os.environ.get("CALIPER_REQUIRE_GPU") == "1" else SKIP
    except Fail as e:
        print(f"caliper_instrument_acceptance FAILED: {e}")
        return 1
    print(json.dumps(res, indent=2))
    print("caliper_instrument_acceptance passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
