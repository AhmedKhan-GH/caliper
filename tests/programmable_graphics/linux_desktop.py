#!/usr/bin/env python3
"""Capture the five native MNIST tabs on a Mac or Linux desktop.

The operator launches MNIST from Demos and closes the Caliper window at the end.
The driver uses the session API to select the other tabs and capture their frames.
"""

import argparse
import base64
import http.client
import json
import math
import os
import queue
import re
import secrets
import struct
import subprocess
import sys
import tempfile
import threading
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "acceptance"))
from desktop_gpu import GPU, RENDERER  # noqa: E402


# Saved tab ids and instrument manifest ids from examples/mnist/instruments.
TABS = {
    "class_separation": ("ai.caliperapp.class-separation", "Class Separation"),
    "stroke_evidence": ("ai.caliperapp.stroke-evidence", "Stroke Evidence"),
    "decision_boundary": ("ai.caliperapp.decision-boundary", "Decision Boundary"),
    "digit_occlusion": ("ai.caliperapp.digit-occlusion", "Digit Occlusion"),
    "spatial_robustness": ("ai.caliperapp.spatial-robustness", "Spatial Robustness"),
}
MNIST_SIDE = 28
MNIST_CLASSES = 10
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class Failure(Exception):
    pass


class NativeLog:
    def __init__(self, output, path):
        self.pending = queue.Queue()
        self.seen = set()
        self.reader = threading.Thread(target=self.read, args=(output, path))
        self.reader.start()

    def read(self, output, path):
        try:
            with output, path.open("w") as log:
                for line in output:
                    # Omit the browser link because it carries a token.
                    if line.startswith("[api] Instruments in a browser"):
                        continue
                    log.write(line)
                    log.flush()
                    line = line.rstrip("\n")
                    stage, _, rest = line.partition("\t")
                    if stage in {"viewer.draw", "first.frame"}:
                        self.pending.put((stage, rest.partition("\t")[0]))
                    elif line.startswith(("[api] ", "[renderer] ")):
                        self.pending.put(line)
        finally:
            self.pending.put(None)

    def wait(self, event):
        while event not in self.seen:
            line = self.pending.get()
            if line is None:
                raise Failure(f"Caliper closed its log before {event}")
            if isinstance(line, str):
                if line.startswith("[renderer] ") and line != f"[renderer] {RENDERER}":
                    raise Failure(f"Expected native {RENDERER}. Caliper reported {line}")
                if line.startswith("[api] not started:"):
                    raise Failure(line)
                if line.startswith("[api] Caliper API on "):
                    line = "api ready"
            self.seen.add(line)


class DesktopApi:
    def __init__(self, api_file, pid, token):
        endpoint = json.loads(api_file.read_text())
        port = endpoint["port"]
        if endpoint["pid"] != pid or endpoint["url"] != f"http://127.0.0.1:{port}/v0":
            raise Failure("Caliper API did not publish the launched app's loopback endpoint")
        self.port = port
        self.headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        self.cursor = 0

    def request(self, path, args=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port)
        try:
            method = "GET" if args is None else "POST"
            connection.request(method, f"/v0/{path}", None if args is None else json.dumps(args), self.headers)
            response = connection.getresponse()
            data = json.loads(response.read())
            if response.status != 200:
                raise Failure(f"{path} returned HTTP {response.status}: {data}")
            return data
        finally:
            connection.close()

    def call(self, command, **args):
        reply = self.request(f"commands/{command}", args)
        if not reply["ok"]:
            raise Failure(f"{command} failed: {reply['error']}")
        return reply["result"]

    def wait(self, kinds, check):
        result = check()
        while not result:
            reply = self.call("events.wait", cursor=self.cursor, kinds=kinds)
            self.cursor = reply["cursor"]
            # An empty long poll has no bearing on readiness.
            if reply["events"] or reply["lost"]:
                result = check()
        return result

    def check_tab(self, workspace, tab):
        items = self.request("instruments")["instruments"]
        demo_items = {
            Path(item["folder"]).name: item for item in items
            if Path(item["folder"]).parent == workspace / "instruments"
        }
        found = {name: item["id"] for name, item in demo_items.items() if item["kind"] == "blueprint"}
        if found != {name: entry[0] for name, entry in TABS.items()}:
            raise Failure(f"The native demo tab list differs from the bundled MNIST instruments: {found}")
        active = [name for name, item in demo_items.items() if item["status"] == "ACTIVE"]
        if active != [tab] or self.call("blueprint.get").get("id") != tab:
            raise Failure(f"Expected native tab {tab}. Active MNIST instruments: {active}")

    def capture_frame(self):
        capture = self.call("capture.frame")
        png = base64.b64decode(capture["png_base64"], validate=True)
        if not png.startswith(PNG_SIGNATURE):
            raise Failure("capture_frame did not return a PNG")
        return png


def finished_run(api, workspace, spec):
    def finished():
        for run in api.call("run.list")["runs"]:
            if not run["managed"] or run["script"] != spec["script"] or run["args"] != spec["args"]:
                raise Failure(f"Expected only the bundled managed MNIST run: {run}")
            if run["state"] in {"failed", "exited", "stopped"}:
                logs = api.call("run.logs", run=run["id"])["lines"]
                raise Failure(f"MNIST ended before it held its final model: {run}\n" + "\n".join(logs))
            if run["state"] == "finished" and run["attached"]:
                state = api.call("run.state")
                if state["attached"] and state["state"] == "finished" and state["step"] == run["step"]:
                    return run
        return None

    run = api.wait(["run"], finished)
    step = run["step"]
    device = None
    done = False
    # The load trace also writes to the managed run log. Its tail can omit the device line.
    output = workspace / "runs" / run["id"] / "output.log"
    for path in (output.with_suffix(".log.1"), output):
        if path.is_file():
            with path.open(errors="replace") as log:
                for line in log:
                    if re.match(rf"^device {GPU}(?::\d+)?, torch .+, mode app$", line):
                        device = line.strip()
                    if line.startswith(f"done  steps={step} "):
                        done = True
    if not device or not step or not done:
        raise Failure(f"The managed MNIST log did not confirm {GPU.upper()} training through the final step")
    return {"id": run["id"], "step": step, "device": device}


def panel_data(api, panel):
    result = api.call("panel.data", panel=panel)
    data = result.get("data") or {}
    piece = data.get("ui_piece") or {}
    if result["error"] or result["state"] or piece.get("state") != "ready" or piece.get("error"):
        raise Failure(f"Panel {panel} is not ready: {result['error'] or result['state'] or piece.get('error')}")
    return data


def tensor_values(data, slot):
    tensor = data.get("tensors", {}).get(slot)
    if not tensor or tensor["truncated"] or not tensor["shape"]:
        raise Failure(f"The panel has no complete {slot} tensor")
    encoded = tensor["values"]
    fmt = {"f32": "<f", "f64": "<d"}[encoded["dtype"]]
    raw = base64.b64decode(encoded["base64"], validate=True)
    values = [value for (value,) in struct.iter_unpack(fmt, raw)]
    if not values or len(values) != math.prod(tensor["shape"]) or not all(map(math.isfinite, values)):
        raise Failure(f"The panel has invalid {slot} tensor values")
    return tensor["shape"], values


def check_labels(data, labels):
    shape, values = tensor_values(data, "labels")
    if values != list(labels[:len(values)]):
        raise Failure("The panel's probe labels differ from the MNIST test split")
    return shape


def check_held_run(api, step):
    run = api.call("run.state")
    if not run["attached"] or run["state"] != "finished" or run["step"] != step:
        raise Failure(f"Expected the attached {GPU.upper()} run at its finished step {step}: {run['state']} at {run['step']}")


def check_panels(api, native, tab, labels, step):
    if tab == "class_separation":
        native.wait(("first.frame", tab))
        data = panel_data(api, "class_projection")
        shape = check_labels(data, labels)
        logits, _ = tensor_values(data, "logits")
        if logits != [math.prod(shape), MNIST_CLASSES] or "trajectory" not in data["tensors"]:
            raise Failure("Class Separation did not resolve its logits and trajectory")
        inspector = panel_data(api, "digit_inspector")
        for slot in ("image_top", "image_bot"):
            tensor_values(inspector, slot)
        return

    def states_ready(ids, ready):
        def check():
            # The finished model stays attached and serves the native pieces' evaluations.
            check_held_run(api, step)
            result = api.call("state.get", ids=ids)
            return ready({item["id"]: item["value"] for item in result["states"]})

        api.wait(["state", "run"], check)

    if tab == "stroke_evidence":
        api.call("state.set", id="stamp_digit", value=labels[0])
        states_ready(["draw_evaluation", "draw_updating"],
                     lambda s: s["draw_evaluation"] and not s["draw_updating"])
        panel, slots = "conv_layers", ("eval_conv1", "eval_conv2", "eval_probs")
    elif tab == "decision_boundary":
        # The morph piece uses -1 during the sweep and publishes a result even without a flip.
        states_ready(["flip_alpha"], lambda s: s["flip_alpha"] != -1)
        panel, slots = "morph_stage", ("bank", "meta", "eval_result", "eval_probs")
    elif tab == "digit_occlusion":
        def scan_ready(states):
            columns = MNIST_SIDE + 1 - states["cover_width"]
            rows = MNIST_SIDE + 1 - states["cover_height"]
            return states["score_step"] == step and states["completed"] == rows * columns

        states_ready(["completed", "cover_width", "cover_height", "score_step"], scan_ready)
        panel, slots = "probe_stage", ("images_0", "eval_result")
    else:  # Spatial Robustness
        states_ready(["sr_land_done", "sr_land_total", "sr_scan_digits", "sr_scan_total", "sr_grid_step"],
                     lambda s: (s["sr_land_done"] == s["sr_land_total"] > 0
                                and s["sr_scan_digits"] == s["sr_scan_total"] > 0 and s["sr_grid_step"] == step))
        panel, slots = "landscape", ("images_0", "eval_reply")

    native.wait(("first.frame", tab))
    data = panel_data(api, panel)
    if tab in {"digit_occlusion", "spatial_robustness"}:
        check_labels(data, labels)
    for slot in slots:
        tensor_values(data, slot)


def drive(api, native, workspace, spec, labels, captures):
    print("In Caliper, open Demos, select MNIST, and click Launch.", flush=True)
    native.wait(("viewer.draw", "class_separation"))
    print("Waiting for the managed MNIST run to finish training.", flush=True)
    run = finished_run(api, workspace, spec)
    for tab, (_, title) in TABS.items():
        print(f"Checking {title} at step {run['step']}.", flush=True)
        if tab != "class_separation":
            api.call("instrument.open", id=tab)
            native.wait(("viewer.draw", tab))
        api.check_tab(workspace, tab)
        check_panels(api, native, tab, labels, run["step"])
        check_held_run(api, run["step"])
        api.check_tab(workspace, tab)
        png = api.capture_frame()
        api.check_tab(workspace, tab)
        (captures / f"{tab}.png").write_bytes(png)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", required=True, type=Path, help="Installed caliper executable in bin or Contents/MacOS")
    parser.add_argument("--work", required=True, type=Path, help="Parent folder for the private acceptance run")
    parser.add_argument("--mnist-data", type=Path, default=Path(os.getenv(
        "CALIPER_MNIST_DATA_DIR", str(Path.home() / ".cache/caliper/mnist"))), help="Existing MNIST cache")
    args = parser.parse_args()
    app = args.app.expanduser().resolve(strict=True)
    if GPU == "mps":
        resources = app.parent.parent / "Resources"
        wheel = next((resources / "python").glob("caliper-*.whl"), None)
        if wheel is None:
            raise Failure(f"The packaged Caliper wheel is missing from {resources}")
        # The installer uses the original data root. The new session uses
        # a private one. Keep the venv path even when python is a symlink.
        root = Path(os.getenv("CALIPER_DATA_DIR") or Path.home() / "Library/Application Support/Caliper")
        python = root.expanduser().absolute() / "venv/bin/python"
        if not python.is_file():
            raise Failure(f"The installed Python runtime is missing from {root}")
        probe = subprocess.run([str(python), "-IB", "-c",
            "import caliper, caliper._producer, caliper._netio, sys; "
            "from importlib.metadata import version; from pathlib import Path; "
            "assert Path(caliper.__file__).is_relative_to(sys.prefix); print(version('caliper'))"],
            capture_output=True, text=True)
        if probe.returncode or probe.stdout.strip() != wheel.name.split("-")[1]:
            raise Failure(f"The installed runtime at {root} does not match {wheel.name}: {probe.stderr.strip()}")
    elif GPU == "cuda":
        if not os.environ.get("DISPLAY"):
            raise Failure("Run this driver in the Linux desktop session with DISPLAY set")
        resources = app.parent.parent / "share/caliper"
        if not (resources / "venv/bin/python").is_file():
            raise Failure(f"The installed Python runtime is missing from {resources}")
    else:
        raise Failure("This test needs a Mac or Linux desktop")
    demo = resources / "examples/mnist"
    manifest = tomllib.loads((demo / "demo.toml").read_text())
    if manifest["id"] != "mnist" or manifest["default_instrument"] != "class_separation":
        raise Failure("The installation does not contain the expected MNIST demo")
    for tab, (instrument, _) in TABS.items():
        record = tomllib.loads((demo / "instruments" / tab / f"{tab}.caliper.toml").read_text())["instrument"]
        if record["id"] != instrument or record["kind"] != "blueprint":
            raise Failure(f"The bundled manifest does not match the native MNIST tab {tab}")

    mnist_data = args.mnist_data.expanduser().resolve()
    raw = mnist_data / "MNIST/raw"
    for split in ("train", "t10k"):
        for file in (f"{split}-images-idx3-ubyte", f"{split}-labels-idx1-ubyte"):
            if not (raw / file).is_file():
                raise Failure(f"Missing MNIST input {raw / file}")
    label_file = (raw / "t10k-labels-idx1-ubyte").read_bytes()
    magic, count = struct.unpack_from(">II", label_file)
    labels = label_file[struct.calcsize(">II"):]
    if magic != 0x801 or not labels or count != len(labels):
        raise Failure("The MNIST test labels have an invalid IDX header")

    args.work.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f"{sys.platform}-desktop-", dir=args.work.resolve()))
    data = work / "data"
    workspace = data / "demos/mnist/workspace"
    captures = work / "captures"
    captures.mkdir()
    env = os.environ.copy()
    for name in ("CALIPER_HIDDEN", "CALIPER_EXIT_AFTER", "CALIPER_AUTOLAUNCH", "CALIPER_WORKSPACE",
                 "CALIPER_INSTRUMENT_PATH", "CALIPER_RUN_PYTHON", "PYTHONPATH", "PYTHONHOME"):
        env.pop(name, None)
    env.update(CALIPER_DATA_DIR=str(data), CALIPER_USER_INSTRUMENTS_DIR=str(work / "instruments"),
               CALIPER_MNIST_DATA_DIR=str(mnist_data), CALIPER_AGENT_OFFLINE="1", CALIPER_LOAD_LOG="/dev/stderr")
    if GPU == "mps":
        env["CALIPER_RUN_PYTHON"] = str(python)
    print(f"Acceptance files are in {work}", flush=True)
    token = secrets.token_urlsafe()
    with tempfile.NamedTemporaryFile(mode="w", dir=work) as token_file:
        token_file.write(token + "\n")
        token_file.flush()
        proc = subprocess.Popen([str(app), "--api", "--api-port", "0", "--api-token-file", token_file.name],
                                cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, errors="replace")
        native = NativeLog(proc.stdout, work / "caliper.log")
        try:
            native.wait(f"[renderer] {RENDERER}")
            native.wait("api ready")
            api = DesktopApi(data / "api.json", proc.pid, token)
            run = drive(api, native, workspace, manifest["run"], labels, captures)
        except Exception as error:
            print(f"Desktop acceptance failed: {error}", file=sys.stderr, flush=True)
            return 1
        finally:
            if proc.poll() is None:
                print("Close the Caliper window with its normal Close button.", flush=True)
            status = proc.wait()
            native.reader.join()
        if status:
            raise Failure(f"Caliper exited with status {status}")
    (work / "result.json").write_text(json.dumps({"run": run, "captures": sorted(p.name for p in captures.iterdir())},
                                                indent=2) + "\n")
    platform = "Mac" if GPU == "mps" else "Linux"
    print(f"{platform} desktop MNIST acceptance passed. Captures are in {captures}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (Failure, OSError, ValueError, KeyError, struct.error) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
