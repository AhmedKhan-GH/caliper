"""The browser's dashboard viewer end to end: the real blueprint page of the hidden app draws the programs of a live MNIST run.

The hidden app and caliper-mcp start as in driver.py. A managed run trains real MNIST with Python MPS
or with the C++ producer that publishes Metal tensors. The saved dashboard has two scene panels:
digit_ring@1 from the workspace and confusion_grid@1 from the blueprint. Both derive outputs must
change as training advances. The viewer opens in headless Chromium with Metal and with SwiftShader.
Once both outputs change, the run pauses. Each fresh WebAssembly mount must draw its panel with the
updated input from the app and report its adapter.

Then the app opens another blueprint, and the page of the saved dashboard must say that the app does not have it open: the
banner, and the state of each panel.

Waits on events and published state only. Exit 0 passes, 77 skips (no app, no torch or Metal, no Node with the web
package, no WebAssembly views), 1 fails. Set CALIPER_REQUIRE_GPU=1 to turn skips into exit 1.

usage: viewer_driver.py --app <caliper> --mcp <caliper-mcp> --python <python> --work <dir> [--cpp-producer <exe>] [--projects webgpu,swiftshader]
"""
import argparse
import base64
import importlib.util
import json
import os
import re
import shutil
import struct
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
PANEL_RESOURCES = {
    "digits": ("digit_bars", "metrics", 10, struct.Struct("<5I2f")),
    "matrix": ("confusion_view", "matrix", 100, struct.Struct("<f")),
}


def page(url, project, mode, refreshed=None):
    args = ["node", str(HERE / "viewer_page.mjs"), "--web", str(ROOT / "web"), "--url", url,
            "--project", project, "--mode", mode]
    if refreshed is not None:
        panels = {panel: {"program": program, "resource": name, "step": refreshed[panel]["step"]}
                  for panel, (program, name, *_) in PANEL_RESOURCES.items()}
        args += ["--checks", json.dumps({"panels": panels, "minPixels": MIN_PIXELS})]
    p = subprocess.run(args, capture_output=True, text=True, timeout=300)
    if p.returncode != 0:
        raise Fail(f"viewer_page.mjs ({project}/{mode}) exited {p.returncode}: {(p.stderr or p.stdout).strip()}")
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
    if not lines:
        raise Fail(f"viewer_page.mjs printed no result (exit {p.returncode}): {p.stderr[-800:]}")
    try:
        return json.loads(lines[-1])
    except json.JSONDecodeError as e:
        raise Fail(f"viewer_page.mjs ({project}/{mode}) returned invalid JSON: {e}; {p.stderr[-800:]}") from e


def read_resources(r):
    resources = {}
    for panel, (program, name, count, _) in PANEL_RESOURCES.items():
        version = r.read(name, count, prog=program)
        if version.get("step") is None:
            return None
        values = version["elements"]
        fields = 7 if panel == "digits" else 1
        if version["count"] != count or len(values) != count or any(len(row) != fields for row in values):
            raise Fail(f"{panel}: unexpected {name} layout at step {version['step']}")
        if panel == "digits":
            valid = all(row[0] == digit and row[1] > 0 and 0 <= row[5] <= 1 for digit, row in enumerate(values))
        else:
            valid = all(0 <= row[0] <= 1 for row in values) and all(
                any(row[0] for row in values[i:i + 10]) for i in range(0, count, 10)
            )
        if not valid:
            raise Fail(f"{panel}: invalid MNIST {name} at step {version['step']}")
        resources[panel] = version
    return resources


def draw_values(panel, elements):
    # The ring height uses accuracy. The grid color uses the matrix cell value.
    return [row[5 if panel == "digits" else 0] for row in elements]


def check_programs_page(project, got, r, early, refreshed):
    if got.get("error"):
        raise Fail(f"{project}: {got['error']}; state {got.get('state')}; console {got.get('console')}")
    programs_by_panel = got.get("programs") or {}
    panel_programs = {
        pid: [(p.get("id"), p.get("module")) for p in m.get("programs", [])]
        for pid, m in programs_by_panel.items()
    }
    expected_programs = {panel: [(program, "running")] for panel, (program, *_) in PANEL_RESOURCES.items()}
    if panel_programs != expected_programs or any(
        not m.get("mounted") or m.get("failed") for m in programs_by_panel.values()
    ):
        raise Fail(
            f"{project}: panel programs are {programs_by_panel}, expected {expected_programs}; console {got.get('console')}"
        )
    evidence = {}
    for panel, (program, name, count, layout) in PANEL_RESOURCES.items():
        frame = (got.get("frames") or {}).get(panel) or {}
        n = frame.get("pixels", 0)
        if n < MIN_PIXELS:
            raise Fail(f"{project}: the panel {panel} holds {n} pixels of its program, under {MIN_PIXELS}")
        adapter = (frame.get("adapter") or "").lower()
        if project == "webgpu":
            adapter_ok = re.search(r"\barchitecture=metal(?:-|\s|$)", adapter) and "swiftshader" not in adapter
        else:
            adapter_ok = project == "swiftshader" and "swiftshader" in adapter
        if not adapter_ok:
            raise Fail(f"{project}: {panel} drew with the WebAssembly adapter {frame.get('adapter')!r}")

        resource = frame["resource"]
        step, stride = resource["step"], resource["stride"]
        if (frame["program"] != program or frame["frames"] <= frame["previousFrames"]
                or resource["resource"] != name or not resource.get("version") or resource["count"] != count
                or step < refreshed[panel]["step"] or stride < layout.size):
            raise Fail(f"{project}: {panel} drew unexpected {name} at step {step} (stride {stride})")
        try:
            raw = base64.b64decode(resource["base64"], validate=True)
            if len(raw) != count * stride:
                raise ValueError(f"{len(raw)} bytes for {count} elements with stride {stride}")
            drawn = [list(layout.unpack_from(raw, i * stride)) for i in range(count)]
        except (ValueError, struct.error) as e:
            raise Fail(f"{project}: invalid {panel}/{name} payload at step {step}: {e}") from e
        native = r.read(name, count, step=step, prog=program)
        if native["step"] != step or native["elements"] != drawn:
            raise Fail(f"{project}: {panel} did not draw the app's {name} version at step {step}")
        before = draw_values(panel, early[panel]["elements"])
        changed = sum(a != b for a, b in zip(before, draw_values(panel, drawn)))
        if not changed:
            raise Fail(f"{project}: {panel} drew unchanged {name} values at step {step}")
        evidence[panel] = {
            "program": program, "resource": name, "baseline_step": early[panel]["step"], "drawn_step": step,
            "drawn_version": resource["version"], "changed_values": changed,
            "frames": frame["frames"], "pixels": n, "adapter": frame["adapter"],
        }
    return evidence


def check_not_open_page(got):
    if got.get("error") or got.get("banner") != NOT_OPEN:
        raise Fail(f"the page of a dashboard that is not open shows {got}")
    panels = got.get("panels") or []
    expected_panels = {
        "digits": "Instrument not open in the app",
        "matrix": "Instrument not open in the app",
    }
    by_id = {p.get("id"): p.get("state") for p in panels}
    if len(panels) != 2 or by_id != expected_panels:
        raise Fail(f"panels of an instrument that is not open are {panels}, expected {expected_panels}")


def check_python_dependencies(python, env):
    pre = subprocess.run([python, "-c", """
import importlib
import sys

for name in sys.argv[1:]:
    try:
        importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name != name:
            raise
        print(f'Missing viewer prerequisite: {name}', file=sys.stderr)
        raise SystemExit(77)
""", "numpy", "torch", "torchvision", "caliper", "caliper._netio", "caliper._producer"],
        env=env, capture_output=True, text=True)
    detail = (pre.stderr or pre.stdout).strip()
    if pre.returncode == SKIP and detail.rsplit("\n", 1)[-1].startswith("Missing viewer prerequisite: "):
        raise Skip(f"Python dependency preflight exited {pre.returncode}: {detail}")
    if pre.returncode != 0:
        raise Fail(f"Python dependency preflight exited {pre.returncode}: {detail}")


def select_producer(a, env, ws, mnist_dir):
    gpu = subprocess.run(
        [a.python, "-c", "import torch; raise SystemExit(0 if torch.backends.mps.is_available() else 3)"],
        env=env, capture_output=True, text=True,
    )
    if gpu.returncode not in (0, 3):
        detail = (gpu.stderr or gpu.stdout or "").strip()[-800:]
        raise Fail(f"PyTorch MPS probe failed with exit {gpu.returncode}: {detail}")

    force_cpp = os.environ.get("CALIPER_VIEWER_FORCE_CPP_PRODUCER") == "1"
    if gpu.returncode == 0 and not force_cpp:
        ws.mkdir(parents=True, exist_ok=True)
        (ws / d.SCRIPT).write_text((ROOT / "python" / "caliper" / "examples" / "mnist.py").read_text())
        return "python-mps"

    if not a.cpp_producer or not Path(a.cpp_producer).is_file():
        raise Skip(f"the C++ Metal producer is required but unavailable: {a.cpp_producer or 'target not configured'}")
    mprobe = subprocess.run([a.cpp_producer, "--check-metal"], env=env, capture_output=True, text=True)
    if mprobe.returncode == 3:
        raise Skip("this machine has no Metal device")
    if mprobe.returncode != 0:
        detail = (mprobe.stderr or mprobe.stdout or "").strip()[-800:]
        raise Fail(f"Metal producer probe failed with exit {mprobe.returncode}: {detail}")

    raw_files = (
        "train-images-idx3-ubyte",
        "train-labels-idx1-ubyte",
        "t10k-images-idx3-ubyte",
        "t10k-labels-idx1-ubyte",
    )
    has_raw = any(
        all((base / f).exists() for f in raw_files)
        for base in (mnist_dir / "MNIST" / "raw", mnist_dir)
    )
    if not has_raw:
        unpack_env = dict(env, CALIPER_MNIST_DATA_DIR=str(mnist_dir))
        unpack = subprocess.run(
            [
                a.python,
                "-c",
                "import os, torchvision; r = os.environ['CALIPER_MNIST_DATA_DIR']; "
                "dl = os.environ.get('CALIPER_AGENT_OFFLINE') != '1'; "
                "torchvision.datasets.MNIST(r, train=True, download=dl); "
                "torchvision.datasets.MNIST(r, train=False, download=dl)",
            ],
            env=unpack_env, capture_output=True, text=True,
        )
        if unpack.returncode != 0:
            detail = (unpack.stderr or unpack.stdout or "").strip()[-800:]
            raise Fail(f"MNIST dataset unpack failed with exit {unpack.returncode}: {detail}")

    ws.mkdir(parents=True, exist_ok=True)
    exe = str(Path(a.cpp_producer).resolve())
    (ws / d.SCRIPT).write_text(
        "import os, subprocess, sys\n"
        "import caliper  # Starts the managed parent watcher.\n"
        f"exe = {exe!r}\n"
        "with subprocess.Popen([exe, '--watch-stdin', '--script-path', os.path.abspath(__file__),\n"
        "                       *sys.argv[1:]], stdin=subprocess.PIPE) as producer:\n"
        "    code = producer.wait()  # Keep the pipe open while the launcher lives.\n"
        "sys.exit(code if code >= 0 else 128 - code)\n"
    )
    return "cpp-metal"


def process_table():
    try:
        rows = subprocess.check_output(["ps", "-axo", "pid=,ppid=,pgid=,stat="], text=True)
    except (OSError, subprocess.CalledProcessError) as e:
        raise Fail(f"could not inspect managed run processes: {e}") from e
    for row in rows.splitlines():
        pid, parent, group, state = row.split()
        yield int(pid), int(parent), int(group), state


def remember_run_groups(app, groups):
    # The runner puts each managed child in its own POSIX process group.
    if app.poll() is None:
        groups.update(pid for pid, parent, group, _ in process_table() if parent == app.pid and pid == group)


def surviving_runs(groups):
    if not groups:
        return []
    # Let the parent watcher and the producer's pipe see the exit. Use the runner's 2 s kill grace.
    end = time.monotonic() + 2
    while True:
        left = sorted(pid for pid, _, group, state in process_table() if group in groups and not state.startswith("Z"))
        if not left or time.monotonic() >= end:
            return left
        time.sleep(0.05)


def build(r, c, app, run_groups):
    r.step("start the MNIST run and pause it")
    r.call("blueprint_new", {"title": "Viewer Check"})
    started = r.call("run_start", {
        "script": d.SCRIPT,
        "args": ["--probe-every", "1", "--probe-size", "512", "--seed", "1", "--pace", "0.015"],
    })
    c.run = started["run"]["id"]
    remember_run_groups(app, run_groups)

    def run_is(state):
        run = c.runs().get(c.run)
        return run and run.get("attached") and run["state"] == state

    c.until("the run is running and attached", lambda: run_is("running"), 120)
    c.until("the first step of the run", lambda: r.run_step(c.run) >= 1, 90)
    r.call("run_pause", {"op": "pause", "run": c.run})
    c.until("the run paused", lambda: run_is("paused"), 60)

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
    early = c.until("digit metrics and confusion matrix from the run", lambda: read_resources(r), 90)

    r.step("later training steps change both derived outputs")

    def refreshed_resources():
        latest = read_resources(r)
        if latest and all(
            latest[panel]["step"] > first["step"] and
            draw_values(panel, latest[panel]["elements"]) != draw_values(panel, first["elements"])
            for panel, first in early.items()
        ):
            return latest
        return None

    def paused_refresh():
        if not refreshed_resources():
            return None
        # Pause training while the fresh browser mounts draw the updated resources.
        r.call("run_pause", {"op": "pause", "run": c.run})
        c.until("the refreshed run is paused and attached", lambda: run_is("paused"), 60)
        latest = refreshed_resources()
        if latest is None:
            r.call("run_pause", {"op": "resume", "run": c.run})
        return latest

    refreshed = c.until("changed digit metrics and confusion matrix on the paused run", paused_refresh, 90)
    return saved.get("id", "viewer_check"), early, refreshed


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
    check_python_dependencies(a.python, env)
    mnist_dir = d.mnist_data_dir()
    if work.exists():
        subprocess.run(["rm", "-rf", str(work)], check=True)
    (work / "data").mkdir(parents=True)
    (work / "user").mkdir()
    ws = work / "workspace"
    ws.mkdir()
    producer_kind = select_producer(a, env, ws, mnist_dir)
    env.update({
        "CALIPER_AGENT_OFFLINE": "1", "CALIPER_HIDDEN": "1", "CALIPER_DATA_DIR": str(work / "data"),
        "CALIPER_USER_INSTRUMENTS_DIR": str(work / "user"), "CALIPER_WINDOW_SIZE": "1280x800",
        "CALIPER_WORKSPACE": str(ws), "CALIPER_RUN_PYTHON": a.python,
        "CALIPER_MNIST_DATA_DIR": str(mnist_dir),
    })
    approvals = work / "approvals.txt"
    approvals.write_text("")
    app, procs, run_groups = None, [], set()
    result = {"producer": producer_kind}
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
        saved_id, early, refreshed = build(r, c, app, run_groups)
        url = json.loads(api_file.read_text())["blueprint_url"] + f"&instrument={saved_id}"
        for project in a.projects.split(","):
            r.step(f"the page draws both programs, {project}")
            got = page(url, project, "programs", refreshed)
            result[project] = check_programs_page(project, got, r, early, refreshed)
        r.step("a saved dashboard that the app does not have open says so")
        r.call("blueprint_new", {"title": "Elsewhere"})
        got = page(url, a.projects.split(",")[0], "not-open")
        result["not_open"] = got
        check_not_open_page(got)
        return result
    finally:
        try:
            transcript.close()
            if app is not None and not run_groups:
                remember_run_groups(app, run_groups)
        finally:
            for p in reversed(procs):
                try:
                    if p.stdin:
                        p.stdin.close()
                except OSError:
                    pass
                gp.stop(p)
        left = surviving_runs(run_groups)
        for pid in left:
            print(f"a child process is left after the app ended: {pid}", file=sys.stderr)
        if left and sys.exc_info()[0] is None:
            raise Fail(f"child processes are left: {left}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--app")
    ap.add_argument("--mcp")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--work", required=True)
    ap.add_argument("--cpp-producer")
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
