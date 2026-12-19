"""The browser's dashboard viewer end to end: the real blueprint page of the hidden app draws the programs of a live MNIST run.

The hidden app and caliper-mcp start as in driver.py, the model runner starts python/caliper/examples/mnist.py, and a
dashboard gets two scene panels that hold programs alone: digit_ring@1 pinned from the WORKSPACE, and
confusion_grid@1 written INLINE into the blueprint. The dashboard is saved, the run trains until metrics are
published, and tests/programmable_graphics/viewer_page.mjs opens the page in Chromium with WebGPU and SwiftShader.
The viewer mode uses the viewer link from the app's API file. The session mode clicks Open in Browser in the app
and uses the link from the hidden app's file hook. In the module's frame task, the verifier counts pixels that differ
from each program panel's background. Each program must run, and each panel must hold pixels of its program.

Then the app opens another blueprint, and the page of the saved dashboard must say that the app does not have it open: the
banner, and the state of each panel. The session mode follows the new instrument in the same browser tab.

Waits on events and published state only. Exit 0 passes, 77 skips a missing prerequisite, and 1 fails.
Set CALIPER_REQUIRE_GPU=1 to fail when a prerequisite is missing.

usage: viewer_driver.py --app <caliper> --mcp <caliper-mcp> --python <python> --work <dir> [--projects webgpu,swiftshader] [--session]
"""
import argparse
from contextlib import contextmanager
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from queue import Queue
from threading import Event, Thread
from urllib.parse import parse_qs, urlsplit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SKIP = 77
_spec = importlib.util.spec_from_file_location("programmable_graphics_driver", HERE / "driver.py")
d = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(d)
gp, Fail, Skip = d.gp, d.Fail, d.Skip

NOT_OPEN = "The app does not have this instrument open. It shows data when the instrument is open in the app."


def send(p, message):
    try:
        p.stdin.write(message + "\n")
        p.stdin.flush()
    except BrokenPipeError:
        raise Fail("the browser verifier closed its input") from None


@contextmanager
def browser_page(url, project, mode, session=False, captures=None):
    cmd = ["node", str(HERE / "viewer_page.mjs"), "--web", str(ROOT / "web"),
           "--project", project, "--mode", mode]
    if session:
        cmd.append("--session")
    if captures is not None:
        cmd.extend(("--captures", str(captures)))
    # The link goes through the pipe. It must not appear in command lines or logs.
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, text=True) as p:
        try:
            send(p, url)
            yield p
        finally:
            if sys.exc_info()[0] is not None and p.poll() is None:
                p.terminate()
            try:
                p.stdin.close()
            except BrokenPipeError:
                pass
            p.wait()
            if p.returncode != 0 and sys.exc_info()[0] is None:
                raise Fail(f"the browser verifier failed ({project}/{mode}, exit {p.returncode})")


def page_result(p, project, mode):
    try:
        result = json.loads(p.stdout.readline())
    except json.JSONDecodeError:
        raise Fail(f"the browser verifier gave no result ({project}/{mode}, exit {p.poll()})") from None
    if result.get("error"):
        raise Fail(f"{project}/{mode}: {result['error']}; state {result.get('state')}; console {result.get('console')}")
    return result


def wait_for_api(stdout, api_outcome):
    try:
        with stdout:
            for line in stdout:
                if line.startswith(b"[api] Caliper API on "):
                    api_outcome.set()
    finally:
        api_outcome.set()


def drain_app_log(stderr, log, handoffs, api_outcome, watch_runs=False):
    try:
        with stderr:
            for raw in stderr:
                log.write(raw)
                log.flush()
                line = raw.rstrip(b"\r\n")
                if line.startswith(b"[api] not started: "):
                    api_outcome.set()
                if (line.startswith((b"[browser] the link of ", b"[ui] stopped", b"[ui] found ", b"[ui] touch "))
                        or line in (b"[ui] left the window", b"[ui] done")
                        or (watch_runs and line.startswith(b"[live] attach failed: "))):
                    handoffs.put(line)
    finally:
        api_outcome.set()
        handoffs.put(None)


def ui_event(handoffs, action):
    line = handoffs.get()
    if line is None:
        raise Fail(f"the app closed its log before {action}")
    if line.startswith(b"[ui] stopped") or line == b"[ui] done":
        raise Fail(f"the app UI script stopped before {action}. See app.log.")
    if line.startswith(b"[live] attach failed: "):
        raise Fail(f"the app refused the run attachment before {action}. See app.log.")
    return line


def wait_for_marker(handoffs, marker):
    notice = f"[ui] touch {marker.name}".encode()
    while ui_event(handoffs, f"publishing {marker.name}") != notice:
        pass
    if not marker.is_file():
        raise Fail(f"the app did not publish {marker.name}")


def open_in_browser(handoffs, gate, link_file, instrument):
    gate.touch()
    # A leave from before this gate can still be in the log queue.
    found = f"[ui] found {gate.name}".encode()
    while ui_event(handoffs, "Open in Browser found its gate") != found:
        pass
    notice = f"[browser] the link of {instrument} on ".encode()
    handed_over = False
    while True:
        line = ui_event(handoffs, "Open in Browser finished")
        if line.startswith(notice) and line.endswith(b" went to CALIPER_TEST_OPEN_URL"):
            handed_over = True
        # The UI script leaves the window after the click and its synchronous
        # link write. Consume this event before releasing the next gate.
        if line == b"[ui] left the window":
            break
    if not handed_over:
        raise Fail("Open in Browser finished without handing over the instrument link. See app.log.")

    try:
        line, newline, extra = link_file.read_text().partition("\n")
        link_file.unlink()
        url = urlsplit(line)
        query = parse_qs(url.query)
        if (newline and not extra and url.scheme == "http" and url.hostname == "127.0.0.1" and url.path == "/v0/blueprint"
                and query.get("instrument") == [instrument] and len(query.get("token", ())) == 1):
            return line
    except (OSError, ValueError):
        pass
    raise Fail("Open in Browser gave an invalid link for the saved instrument")



def check_programs(project, got):
    states = {p["id"]: p.get("module") for p in got["programs"]}
    if states != {"digit_bars": "running", "confusion_view": "running"}:
        raise Fail(f"{project}: the page's programs are {got['programs']}, not both running; console {got.get('console')}")
    for panel in ("digits", "matrix"):
        n = (got.get("counts") or {}).get(panel, 0)
        # These panels contain only their program. A blank draw has no foreground.
        if not n:
            raise Fail(f"{project}: the {panel} program drew only its background")
    return {k: got.get(k) for k in ("counts", "programs", "session", "adapter") if k in got}


def check_not_open(got):
    if got.get("banner") != NOT_OPEN:
        raise Fail(f"the page of a dashboard that is not open shows {got}")
    if any(p["state"] != "Instrument not open in the app" for p in got["panels"]):
        raise Fail(f"a panel of an instrument that is not open shows another state: {got['panels']}")
    return got


class ViewerCheck(gp.Check):
    def until(self, what, pred, limit=None):
        # An empty long poll does not decide success or failure.
        while True:
            value = pred()
            if value:
                return value
            if self.process.poll() is not None:
                raise Fail(f"The app exited before {what}")
            if self.run:
                run = self.runs().get(self.run)
                if run and run["state"] in {"failed", "stopped", "exited"}:
                    raise Fail(f"The run {run['state']} before {what}")
            batch = self.mcp.body("events_wait", {"cursor": self.cursor})
            self.cursor = batch.get("cursor", self.cursor)
            self.events.extend(batch.get("events", []))

    def compiled(self, program, half):
        """The compiled event of one half of a program. Its refused or stopped event ends the wait as a failure."""
        def outcome():
            for e in self.events:
                if e.get("kind") != "program" or e.get("program") != program:
                    continue
                if e.get("change") == "compiled" and e.get("half") == half:
                    return e
                if e.get("change") in ("refused", "stopped") and e.get("half") in (half, None):
                    raise Fail(f"{program} {half} {e['change']}: {e.get('code')} {e.get('message')}")
            return None
        return self.until(f"{program} {half} compiled", outcome)


def build(r, c, device):
    r.step("start the MNIST run and pause it")
    r.call("blueprint_new", {"title": "Viewer Check"})
    r.call("run_start", {
        "script": d.SCRIPT,
        "args": ["--device", device, "--probe-every", "1", "--probe-size", "512", "--seed", "1"],
    })
    c.run = c.until("a run", lambda: next(iter(c.runs()), None))
    c.until("the run is running and attached",
            lambda: (lambda x: x and x["state"] == "running" and x.get("attached"))(c.runs().get(c.run)))
    c.pids.update(gp.pids_of(c.ws / d.SCRIPT))
    c.until("the first step of the run", lambda: r.run_step(c.run) >= 1)
    r.call("run_pause", {"op": "pause", "run": c.run})
    c.until("the run paused", lambda: (c.runs().get(c.run) or {}).get("state") == "paused")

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
            c.compiled(prog, half)
    c.until("a metrics version", lambda: (lambda b: b if b.get("count") == 10 else None)(r.read("metrics", 10)))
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
           if k not in ("CALIPER_API", "CALIPER_AUTOLAUNCH", "CALIPER_EXIT_AFTER", "CALIPER_INSTRUMENT_PATH",
                        "CALIPER_COMMAND_SCRIPT", "CALIPER_TEST_UI", "CALIPER_TEST_BLUEPRINT_UI", "CALIPER_TEST_OPEN_URL")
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
    if sys.platform == "linux":
        device = "cuda"
        available = "torch.cuda.is_available()"
    else:
        device = "mps"
        available = "torch.backends.mps.is_available()"
    gpu = subprocess.run([a.python, "-c", f"import torch; raise SystemExit(0 if {available} else 3)"],
                         env=env, capture_output=True, text=True)
    if gpu.returncode == 3:
        raise Skip(f"PyTorch {device.upper()} is unavailable on this machine")
    if gpu.returncode != 0:
        detail = gpu.stderr.strip() or gpu.stdout.strip()
        raise Fail(f"PyTorch {device.upper()} probe failed (exit {gpu.returncode}): {detail}")
    if work.exists():
        subprocess.run(["rm", "-rf", str(work)], check=True)
    work.mkdir(parents=True, mode=0o700)
    (work / "data").mkdir()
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
    app_env = dict(env, CALIPER_TEST_APPROVALS=str(approvals))
    projects = a.projects.split(",")
    link_file = work / "browser-link"
    if a.session:
        # The first project also checks the tab replacement. Run it last
        # because a new Open in Browser action ends the previous session.
        projects = projects[1:] + projects[:1]
        gates = [work / f"open-browser-{i}" for i in range(len(projects))]
        steps = ["patience event", "setup dismiss"]
        for gate in gates:
            steps.extend((f"wait-file {gate}", "page blueprint", "click page:browser", "leave"))
        tab_gate = work / "open-replacement-tab"
        steps.extend((f"wait-file {tab_gate}", "click tab:viewer_replacement",
                      "tab viewer_replacement", f"touch {work / 'replacement-selected'}"))
        app_env.update(CALIPER_TEST_OPEN_URL=str(link_file), CALIPER_TEST_BLUEPRINT_UI="; ".join(steps))
    procs, c, result = [], None, {}
    readers, alog = [], None
    api_file = work / "data" / "api.json"
    transcript = open(work / "transcript.jsonl", "w")
    try:
        alog = (work / "app.log").open("wb")
        # The API announces startup after it writes api.json. Its announcement contains credentials.
        # Discard stdout and use stderr for API refusals and the Open in Browser handoff.
        app = subprocess.Popen([a.app, "--hidden", "--api", "--api-port", "0"], env=app_env,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        procs.append(app)
        api_outcome = Event()
        handoffs = Queue()
        for reader in (
            Thread(target=wait_for_api, args=(app.stdout, api_outcome)),
            Thread(target=drain_app_log, args=(app.stderr, alog, handoffs, api_outcome)),
        ):
            reader.start()
            readers.append(reader)
        api_outcome.wait()
        if not api_file.is_file():
            raise Fail("The app did not start its API. See app.log.")
        mcp = gp.Mcp([a.mcp, "--api-file", str(api_file)], env)
        procs.append(mcp.p)
        mcp.request("server/discover", {})
        c = ViewerCheck(mcp, ws, work, work / "captures", HERE)
        c.process = app
        r = d.Run(c, approvals, transcript)
        saved_id = build(r, c, device)
        if a.session:
            r.call("blueprint_new", {"title": "Elsewhere"})
            r.call("panel_create", {"id": "replacement", "primitive": "text", "title": "Elsewhere",
                                    "options": {"text": "Replacement instrument"}})
            r.call("instrument_save", {"id": "viewer_replacement"})
            r.call("instrument_open", {"id": saved_id})
        if not a.session:
            url = json.loads(api_file.read_text())["blueprint_url"] + f"&instrument={saved_id}"
        for i, project in enumerate(projects):
            r.step(f"the page draws both programs, {project}")
            keep_open = a.session and i == len(projects) - 1
            if a.session:
                url = open_in_browser(handoffs, gates[i], link_file, saved_id)
            with browser_page(url, project, "session" if keep_open else "programs", a.session, work) as page:
                result[project] = check_programs(project, page_result(page, project, "programs"))
                if keep_open:
                    r.step("the open browser session follows the replacement instrument")
                    tab_gate.touch()
                    wait_for_marker(handoffs, work / "replacement-selected")
                    send(page, "viewer_replacement")
                    result["replacement"] = page_result(page, project, "replacement")
        if not a.session:
            r.step("a saved dashboard that the app does not have open says so")
            r.call("blueprint_new", {"title": "Elsewhere"})
            with browser_page(url, projects[0], "not-open") as page:
                result["not_open"] = check_not_open(page_result(page, projects[0], "not-open"))
        return result
    finally:
        transcript.close()
        for p in reversed(procs):
            try:
                if p.stdin:
                    p.stdin.close()
            except OSError:
                pass
            if p is app and p.poll() is None:
                p.terminate()
            p.wait()
        for reader in readers:
            reader.join()
        if alog is not None:
            alog.close()
        link_file.unlink(missing_ok=True)
        api_file.unlink(missing_ok=True)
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
    ap.add_argument("--session", action="store_true")
    a = ap.parse_args()
    name = "caliper_browser_session_acceptance" if a.session else "caliper_dashboard_viewer_acceptance"
    try:
        res = run(a)
    except Skip as e:
        if os.environ.get("CALIPER_REQUIRE_GPU") == "1":
            print(f"{name} FAILED: {e}")
            return 1
        print(f"{name} skipped: {e}")
        return SKIP
    except Fail as e:
        print(f"{name} FAILED: {e}")
        return 1
    print(json.dumps(res, indent=1, default=str)[:4000])
    print(f"{name} passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
