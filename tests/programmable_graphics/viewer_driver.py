"""The browser's dashboard viewer end to end: the real blueprint page of the hidden app draws the programs of a live MNIST run.

The hidden app and caliper-mcp start as in driver.py, the model runner starts python/caliper/examples/mnist.py, and a
dashboard gets two scene panels that hold programs alone: digit_ring@1 pinned from the WORKSPACE, and
confusion_grid@1 written INLINE into the blueprint. The dashboard is saved, the run trains until metrics are
published, and tests/programmable_graphics/viewer_page.mjs opens the viewer link of the app's API file, which
carries the viewer token, in headless Chromium, with a WebGPU adapter and with SwiftShader. In the page, in the same
task as each frame of the module, it counts the pixels of each program panel that differ from the panel's background,
and reads the page's list of programs. Each program must be running, and each panel must hold pixels of its program.

Then the app opens another blueprint, and the page of the saved dashboard must say that the app does not have it open: the
banner, and the state of each panel.

Waits on events and published state only. Exit 0 passes, 77 skips a missing prerequisite, and 1 fails.
Set CALIPER_REQUIRE_GPU=1 to fail when a prerequisite is missing.

usage: viewer_driver.py --app <caliper> --mcp <caliper-mcp> --python <python> --work <dir> [--projects webgpu,swiftshader]
"""
import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SKIP = 77
_spec = importlib.util.spec_from_file_location("programmable_graphics_driver", HERE / "driver.py")
d = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(d)
gp, Fail, Skip = d.gp, d.Fail, d.Skip

# The pixels that a panel's program draws at least: the digit ring columns and labels, the confusion grid cells and labels.
MIN_PIXELS = 500
NOT_OPEN = "The app does not have this instrument open. It shows data when the instrument is open in the app."


def page(url, project, mode):
    p = subprocess.run(["node", str(HERE / "viewer_page.mjs"), "--web", str(ROOT / "web"), "--url", url,
                        "--project", project, "--mode", mode], capture_output=True, text=True, timeout=300)
    if p.returncode != 0:
        detail = (p.stderr.strip() or p.stdout.strip())[-800:]
        raise Fail(f"viewer_page.mjs failed ({project}/{mode}, exit {p.returncode}): {detail}")
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
    if not lines:
        detail = (p.stderr.strip() or p.stdout.strip())[-800:]
        raise Fail(f"viewer_page.mjs printed no result (exit {p.returncode}): {detail}")
    return json.loads(lines[-1])


def build(r, c):
    r.step("start the MNIST run and pause it")
    r.call("blueprint_new", {"title": "Viewer Check"})
    r.call("run_start", {
        "script": d.SCRIPT,
        "args": ["--device", "mps", "--probe-every", "1", "--probe-size", "512", "--seed", "1", "--pace", "0.015"],
    })
    c.run = c.until("a run", lambda: next(iter(c.runs()), None), 60)
    c.until("the run is running and attached",
            lambda: (lambda x: x and x["state"] == "running" and x.get("attached"))(c.runs().get(c.run)), 120)
    c.pids.update(gp.pids_of(c.ws / d.SCRIPT))
    c.until("the first step of the run", lambda: r.run_step(c.run) >= 1, 90)
    r.call("run_pause", {"op": "pause", "run": c.run})
    c.until("the run paused", lambda: (c.runs().get(c.run) or {}).get("state") == "paused", 60)

    r.step("a workspace piece and an inline piece in two scene panels, saved")
    ring = d.piece_args(d.PIECES_DIR / "digit_ring")
    grid = d.piece_args(d.PIECES_DIR / "confusion_grid")
    r.call("piece_update", {"piece": ring})
    for pid, title in (("digits", "Digit Ring"), ("matrix", "Confusion Matrix")):
        r.call("panel_create", {"id": pid, "primitive": "scene", "title": title, "bind": {"scene": "live:model"},
                                "options": {"exclude": ["**"]}})
    binds = {"logits": "live:probe.logits", "targets": "live:probe.labels"}
    r.call("program_create", {
        "id": "digit_bars", "title": "Digit Ring",
        "piece": {"name": "digit_ring", "version": 1, "from": "workspace"},
        "panel": "digits", "bind": binds, "params": {"scale": 1.0},
    })
    r.call("program_create", {
        "id": "confusion_view", "title": "Confusion Matrix",
        "inline": grid, "panel": "matrix", "bind": binds,
        "params": {"digit": 0, "picked": 0, "gain": 1.0},
    })
    for pid in ("digits", "matrix"):
        r.call("panel_patch", {"id": pid, "patch": {"bind": {"scene": None}, "options": {"exclude": None}}})
    blueprint = r.call("blueprint_get", {})["json"]
    froms = {p["id"]: p["piece"]["from"] for p in blueprint.get("program", [])}
    if froms != {"digit_bars": "workspace", "confusion_view": "inline"}:
        raise Fail(f"the programs pin {froms}, not a workspace piece and an inline piece")
    saved = r.call("instrument_save", {"id": "viewer_check"})

    r.step("both programs compile, the run goes on")
    r.call("run_pause", {"op": "resume", "run": c.run})
    for prog in ("digit_bars", "confusion_view"):
        for half in ("derive", "draw"):
            c.event(f"{prog} {half} compiled", {"kind": "program", "program": prog, "change": "compiled", "half": half}, 120)
    c.until("a metrics version", lambda: (lambda b: b if b.get("count") == 10 else None)(r.read("metrics", 10)), 90)
    return saved.get("id", "viewer_check")


def run(a):
    work = Path(a.work).resolve()
    for exe in (a.app, a.mcp):
        if not exe or not Path(exe).exists():
            raise Skip(f"{exe or 'a program'} is not built")
    if not shutil.which("node") or not (ROOT / "web" / "node_modules" / "@playwright" / "test").exists():
        raise Skip("needs Node and the web package's dependencies (npm ci in web/) for headless Chromium")
    views = ROOT / "python" / "caliper" / "_web"
    if not all((views / f).exists() for f in ("caliper-views-loader.js", "caliper-views.js", "caliper-views.wasm")):
        raise Skip(f"needs the WebAssembly views in {views} (scripts/build_wasm.py or scripts/fetch_wasm.py)")
    env = {k: v for k, v in os.environ.items()
           if k not in ("CALIPER_API", "CALIPER_AUTOLAUNCH", "CALIPER_EXIT_AFTER", "CALIPER_INSTRUMENT_PATH")
           and not k.startswith("CALIPER_RUN_")}
    env["PYTHONPATH"] = str(ROOT / "python") + os.pathsep + env.get("PYTHONPATH", "")
    pre = subprocess.run([a.python, "-c", """
import importlib
import sys

for name in sys.argv[1:]:
    try:
        importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name != name:
            raise
        print(f"Missing viewer prerequisite: {name}", file=sys.stderr)
        raise SystemExit(77)
""", "numpy", "torch", "torchvision", "caliper", "caliper._netio", "caliper._producer"],
        env=env, capture_output=True, text=True)
    detail = pre.stderr.strip() or pre.stdout.strip()
    if pre.returncode == SKIP and any(ln.startswith("Missing viewer prerequisite: ") for ln in detail.splitlines()):
        raise Skip(detail)
    if pre.returncode != 0:
        raise Fail(f"Python dependency check failed (exit {pre.returncode}): {detail}")
    gpu = subprocess.run([a.python, "-c", "import torch; raise SystemExit(0 if torch.backends.mps.is_available() else 3)"],
                         env=env, capture_output=True, text=True)
    if gpu.returncode == 3:
        raise Skip("PyTorch MPS is unavailable on this machine")
    if gpu.returncode != 0:
        detail = gpu.stderr.strip() or gpu.stdout.strip()
        raise Fail(f"PyTorch MPS probe failed (exit {gpu.returncode}): {detail}")
    if work.exists():
        subprocess.run(["rm", "-rf", str(work)], check=True)
    (work / "data").mkdir(parents=True)
    (work / "user").mkdir()
    ws = work / "workspace"
    ws.mkdir()
    (ws / d.SCRIPT).write_text((ROOT / "python" / "caliper" / "examples" / "mnist.py").read_text())
    env.update({
        "CALIPER_AGENT_OFFLINE": "1", "CALIPER_HIDDEN": "1", "CALIPER_DATA_DIR": str(work / "data"),
        "CALIPER_USER_INSTRUMENTS_DIR": str(work / "user"), "CALIPER_WINDOW_SIZE": "1280x800",
        "CALIPER_WORKSPACE": str(ws), "CALIPER_RUN_PYTHON": a.python,
        "CALIPER_MNIST_DATA_DIR": str(d.mnist_data_dir()),
    })
    approvals = work / "approvals.txt"
    approvals.write_text("")
    procs, c, result = [], None, {}
    transcript = open(work / "transcript.jsonl", "w")
    try:
        alog = open(work / "app.log", "w")
        app = subprocess.Popen([a.app, "--hidden", "--api", "--api-port", "0"],
                               env=dict(env, CALIPER_TEST_APPROVALS=str(approvals)), stdout=alog,
                               stderr=subprocess.STDOUT, text=True)
        procs.append(app)
        api_file = work / "data" / "api.json"
        end = time.monotonic() + 90
        while not api_file.exists():
            if app.poll() is not None or time.monotonic() > end:
                raise Fail("the app ended or wrote no API file within 90 seconds")
            time.sleep(0.05)   # polls published state: the file the app writes when its API listens
        mcp = gp.Mcp([a.mcp, "--api-file", str(api_file)], env)
        procs.append(mcp.p)
        mcp.request("server/discover", {})
        c = gp.Check(mcp, ws, work, work / "captures", HERE)
        c.app, c.mcp_path = a.app, a.mcp
        r = d.Run(c, approvals, transcript)
        saved_id = build(r, c)
        url = json.loads(api_file.read_text())["blueprint_url"] + f"&instrument={saved_id}"
        for project in a.projects.split(","):
            r.step(f"the page draws both programs, {project}")
            got = page(url, project, "programs")
            result[project] = {k: got.get(k) for k in ("counts", "programs", "error")}
            if got.get("error"):
                raise Fail(f"{project}: {got['error']}; console {got.get('console')}")
            states = {p["id"]: p["module"] for m in got["programs"].values() for p in m["programs"]}
            if states != {"digit_bars": "running", "confusion_view": "running"}:
                raise Fail(f"{project}: the page's programs are {got['programs']}, not both running; console {got.get('console')}")
            for panel in ("digits", "matrix"):
                n = (got.get("counts") or {}).get(panel, 0)
                if n < MIN_PIXELS:
                    raise Fail(f"{project}: the panel {panel} holds {n} pixels of its program, under {MIN_PIXELS}")
        r.step("a saved dashboard that the app does not have open says so")
        r.call("blueprint_new", {"title": "Elsewhere"})
        got = page(url, a.projects.split(",")[0], "not-open")
        result["not_open"] = got
        if got.get("error") or got.get("banner") != NOT_OPEN:
            raise Fail(f"the page of a dashboard that is not open shows {got}")
        if any(p["state"] != "Instrument not open in the app" for p in got["panels"]):
            raise Fail(f"a panel of an instrument that is not open shows another state: {got['panels']}")
        return result
    finally:
        transcript.close()
        for p in reversed(procs):
            try:
                if p.stdin:
                    p.stdin.close()
            except OSError:
                pass
            gp.stop(p)
        if c is not None:
            left = [pid for pid in sorted(c.pids) if gp.alive(pid)]
            if left and sys.exc_info()[0] is None:
                raise Fail(f"child processes are left: {left}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--app")
    ap.add_argument("--mcp")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--work", required=True)
    ap.add_argument("--projects", default="webgpu,swiftshader")
    a = ap.parse_args()
    try:
        res = run(a)
    except Skip as e:
        if os.environ.get("CALIPER_REQUIRE_GPU") == "1":
            print(f"caliper_dashboard_viewer_acceptance FAILED: {e}")
            return 1
        print(f"caliper_dashboard_viewer_acceptance skipped: {e}")
        return SKIP
    except Fail as e:
        print(f"caliper_dashboard_viewer_acceptance FAILED: {e}")
        return 1
    print(json.dumps(res, indent=1, default=str)[:4000])
    print("caliper_dashboard_viewer_acceptance passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
