#!/usr/bin/env python3
"""The driver of the GPU programs acceptance test and its check script.

It starts the hidden app with no script and caliper-mcp as a child over stdio, copies python/caliper/examples/mnist.py
into a throwaway workspace, and sends tests/gpu_programs/transcript.jsonl through the MCP tools. The model runner of
the app starts the training script, and the script runs the programs of the agent in its own process on the live
tensors. The driver waits on events and on published state, never for a fixed time. It runs without a window
and without the network. Exit code 0 passes, 77 skips (no app, no Torch, no desktop GPU, no producer module, no WGSL
compiler library), 1 fails.

usage: driver.py --app <caliper> --mcp <caliper-mcp> --python <python> --work <dir>
                 [--capture-dir <dir>] [--transcript <file>]
"""
import argparse
import base64
import hashlib
import json
import math
import os
import re
import signal
import struct
import subprocess
import sys
import threading
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SKIP = 77
ACCEPTANCE = str(HERE.parent / "acceptance")
if ACCEPTANCE not in sys.path:
    sys.path.insert(0, ACCEPTANCE)
from desktop_gpu import GPU, check_gpu, check_renderer

META = {"io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientCapabilities": {},
        "io.modelcontextprotocol/clientInfo": {"name": "gpu-programs-check", "version": "1"}}
# The decisions the person gives at the cards, through the app's test seam. Each line decides the oldest
# waiting card of its command. A line that finds no card waits for one and does no harm.
APPROVALS = (["approve blueprint.new mcp", "approve run.start mcp", "approve run.stop mcp",
              "approve intervene.set mcp", "approve intervene.clear mcp"]
             + ["approve panel.create mcp"] * 3 + ["approve source.add mcp"] * 2
             + ["approve piece.update mcp"] * 2 + ["approve program.create mcp"] * 5)
LOSS = re.compile(r"step (\d+) loss ([0-9.eE+-]+)")
LOSS_SAMPLES = 5


class Fail(Exception):
    pass


class Skip(Exception):
    pass


def require_compiler(code):
    if code == "program.compiler_unavailable":
        raise Skip("the build has no WGSL compiler library (CALIPER_WGSL_FROM_SOURCE=ON builds it)")


class Lines:
    """Keep process output and wake the reader for each line or EOF."""

    def __init__(self, stream, path, private_prefixes=()):
        self.lines = []
        self.closed = False
        self.changed = threading.Condition()
        self.reader = threading.Thread(target=self._read, args=(stream, path, private_prefixes), daemon=True)
        self.reader.start()

    def _read(self, stream, path, private_prefixes):
        try:
            with stream, path.open("w") as log:
                for raw in stream:
                    if not raw.startswith(private_prefixes):
                        log.write(raw)
                        log.flush()
                    with self.changed:
                        self.lines.append(raw.rstrip("\n"))
                        self.changed.notify_all()
        finally:
            with self.changed:
                self.closed = True
                self.changed.notify_all()

    def wait_for(self, pattern, what, *, refused=None):
        rx = re.compile(pattern)
        with self.changed:
            seen = 0
            while True:
                while seen < len(self.lines):
                    line = self.lines[seen]
                    seen += 1
                    if refused and line.startswith(refused):
                        raise Fail(line)
                    match = rx.search(line)
                    if match:
                        return match
                if self.closed:
                    raise Fail(f"The process ended before {what}")
                self.changed.wait()


def app_ready(app, work):
    """Wait for the renderer and the API file announcement."""
    output = Lines(app.stdout, work / "app.log", ("[api] Caliper API on ", "[api] Instruments in a browser "))
    refused = "[api] not started:"
    renderer = output.wait_for(r"^\[renderer\] (\S+)", "the renderer started", refused=refused)
    check_renderer(renderer.group(1), Skip)
    output.wait_for(r"^\[api\] Caliper API on ", "the API started", refused=refused)
    if not (work / "data" / "api.json").is_file():
        raise Fail("The API started without an API file. See app.log.")
    return output


def wait_scene(output, panel):
    return output.wait_for(rf"^\[ui\] panel {re.escape(panel)} draws its scene$",
                           f"panel {panel} drew its scene",
                           refused=("[ui] stopped", "[live] session ended:"))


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

    def body(self, tool, arguments):
        r = self.call(tool, arguments)
        if r.get("isError"):
            self.check_compiler(r)
            raise Fail(f"{tool} answered an error: {json.dumps(r)[:800]}")
        return r.get("structuredContent", {})

    @staticmethod
    def check_compiler(reply):
        if not reply.get("isError"):
            return
        for block in reply.get("content", []):
            if block.get("type") == "text":
                try:
                    error = json.loads(block["text"])["error"]
                except (KeyError, TypeError, ValueError):
                    continue
                if isinstance(error, dict):
                    require_compiler(error.get("code"))


def stop(p):
    """Request shutdown and wait for the child to exit."""
    if p.poll() is None:
        p.terminate()
    p.wait()


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # A zombie has no code to run: it counts as ended.
    st = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(st) and not st.startswith("Z")


def pids_of(script_path):
    """The pids of the processes whose command line names the script file."""
    out = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True).stdout
    found = []
    for line in out.splitlines():
        pid, _, cmd = line.strip().partition(" ")
        if str(script_path) in cmd and int(pid) != os.getpid():
            found.append(int(pid))
    return found


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def package_files():
    """The files of the installed Python package: the sources and the native modules, not the caches."""
    pkg = ROOT / "python" / "caliper"
    return sorted(p for p in pkg.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc")


def decode_png(data):
    """The pixels of an 8-bit RGB or RGBA PNG as an array of height x width x channels."""
    import numpy as np
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise Fail("a capture is not a PNG")
    p, idat, hdr = 8, [], None
    while p < len(data):
        n, t = struct.unpack(">I4s", data[p:p + 8])
        if t == b"IHDR":
            hdr = struct.unpack(">IIBBBBB", data[p + 8:p + 21])
        elif t == b"IDAT":
            idat.append(data[p + 8:p + 8 + n])
        p += 12 + n
    w, h, depth, ctype, _, _, interlace = hdr
    if depth != 8 or ctype not in (2, 6) or interlace:
        raise Fail(f"a capture is a PNG of a kind the driver does not read: {hdr}")
    bpp = 3 if ctype == 2 else 4
    stride = w * bpp
    raw = zlib.decompress(b"".join(idat))
    out = np.zeros((h, stride), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.uint8)
    for y in range(h):
        base = y * (stride + 1)
        f = raw[base]
        cur = np.frombuffer(raw, dtype=np.uint8, count=stride, offset=base + 1).copy()
        if f == 1:
            cur = cur.reshape(w, bpp).cumsum(axis=0, dtype=np.uint8).reshape(-1)
        elif f == 2:
            cur += prev
        elif f in (3, 4):
            c, pv = cur.tolist(), prev.tolist()
            for i in range(stride):
                a = c[i - bpp] if i >= bpp else 0
                b = pv[i]
                if f == 3:
                    c[i] = (c[i] + ((a + b) >> 1)) & 255
                else:
                    cc = pv[i - bpp] if i >= bpp else 0
                    pa, pb, pc = abs(b - cc), abs(a - cc), abs(a + b - 2 * cc)
                    c[i] = (c[i] + (a if (pa <= pb and pa <= pc) else (b if pb <= pc else cc))) & 255
            cur = np.array(c, dtype=np.uint8)
        out[y] = cur
        prev = cur
    return out.reshape(h, w, bpp)


def changed_pixels(before, after, tolerance=24):
    import numpy as np
    delta = before[..., :3].astype(int) - after[..., :3].astype(int)
    return int((np.abs(delta).max(axis=2) > tolerance).sum())


class Check:
    """One run of the transcript: the connection, the event cursor, the captures and the pids seen."""

    def __init__(self, mcp, ws, work, capture_dir, programs_dir):
        self.mcp = mcp
        self.ws = ws
        self.work = work
        self.capture_dir = Path(capture_dir) if capture_dir else work / "captures"
        self.programs_dir = programs_dir
        self.cursor = 0
        self.events = []
        self.pids = set()
        self.images = {}
        self.hashes = {}
        self.result = {}
        self.run = None
        self.process = None

    # -- waits on events and on published state -------------------------------------------------------
    def read_events(self, *, wait=False):
        args = {"cursor": self.cursor}
        if not wait:
            args["timeout_s"] = 0  # Read the journal while the predicate checks published state.
        b = self.mcp.body("events_wait", args)
        self.cursor = b.get("cursor", self.cursor)
        self.events.extend(b.get("events", []))

    def until(self, what, pred, *, program=None, wait=False):
        while True:
            if self.process is not None and self.process.poll() is not None:
                raise Fail(f"The app exited before {what}")
            if program:
                self.check_program_events(program)
            v = pred()
            if v:
                return v
            if self.run:
                run = self.runs().get(self.run)
                if run and run["state"] in {"failed", "finished", "stopped", "exited"}:
                    raise Fail(f"The run ended before {what}: {run}")
            self.read_events(wait=wait)

    def check_program_events(self, program):
        for e in self.events:
            if e.get("kind") != "program" or e.get("program") != program:
                continue
            code = e.get("code")
            # The script can advertise the resources capability after attachment.
            if e.get("change") == "stopped" or (
                e.get("change") == "refused" and code != "program.resources_unavailable"
            ):
                require_compiler(code)
                raise Fail(f"{program} {e.get('half', '')} {e['change']}: {code} {e.get('message')}")

    def event(self, what, match, *, after=0):
        """The first event, seen or to come, whose fields hold every key of `match`."""
        def find():
            for e in self.events:
                if e["seq"] <= after:
                    continue
                if all(e.get(k) == v for k, v in match.items()):
                    return e
            return None
        program = None
        if match.get("kind") == "program" and match.get("change") not in {"refused", "stopped"}:
            program = match["program"]
        return self.until(what, find, program=program, wait=True)

    def runs(self):
        return {r["id"]: r for r in self.mcp.body("run_list", {}).get("runs", [])}

    def run_state(self):
        return self.mcp.body("run_state", {"run": self.run})

    def step_of_run(self):
        return self.run_state().get("step") or 0

    def run_pause(self, op):
        """Approve one request and wait for the model to publish the requested state."""
        before = self.step_of_run() if op == "step" else 0
        with (self.work / "approvals.txt").open("a") as decisions:
            decisions.write("approve run.pause mcp\n")
        self.mcp.body("run_pause", {"run": self.run, "op": op})
        expected = "running" if op == "resume" else "paused"

        def acknowledged():
            run = self.run_state()
            return run["state"] == expected and (run.get("step") or 0) > before

        self.until(f"the run acknowledges {op} as {expected}", acknowledged)

    def wait_run_exit(self, run):
        self.run = None

        def exited():
            entry = self.runs().get(run) or {}
            if entry.get("state") == "failed":
                raise Fail(f"The run failed before it exited: {entry}")
            return entry.get("state") == "exited"

        self.until(f"run {run} exited", exited, wait=True)

    def status(self, pid):
        b = self.mcp.body("program_status", {})
        for item in b.get("programs", []):
            if item.get("id") == pid:
                return item
        return None

    def losses(self):
        lines = self.mcp.body("run_logs", {"run": self.run, "lines": 200}).get("lines", [])
        out = []
        for line in lines:
            m = LOSS.search(line)
            if m:
                out.append((int(m.group(1)), float(m.group(2))))
        return out

    def loss_after(self, step):
        """Step the paused run until it prints the loss samples for this phase."""
        while True:
            got = [x for x in self.losses() if x[0] > step]
            if len(got) >= LOSS_SAMPLES:
                return got[:LOSS_SAMPLES]
            self.run_pause("step")

    def wait_draw(self, program, *, step=None, after=None):
        def drawn():
            draw = (self.status(program) or {}).get("draw") or {}
            resource = draw.get("resource_step")
            if draw.get("state") != "running" or resource is None:
                return None
            if (step is not None and resource != step) or (after is not None and resource <= after):
                return None
            return draw
        return self.until(f"the draw half of {program} uses a resource version", drawn, program=program)

    # -- captures ---------------------------------------------------------------------------------------
    def capture(self, name, panel=None):
        self.capture_dir.mkdir(parents=True, exist_ok=True)
        r = self.mcp.call("capture_frame", {})
        if r.get("isError"):
            raise Fail(f"capture_frame failed: {json.dumps(r)[:400]}")
        data = base64.b64decode(next(c for c in r["content"] if c["type"] == "image")["data"])
        out = self.capture_dir / (name + ".png")
        out.write_bytes(data)
        self.images[name] = decode_png(data)
        paths = [str(out)]
        if panel:
            r = self.mcp.call("panel_render", {"id": panel, "width": 640, "height": 480})
            if r.get("isError"):
                raise Fail(f"panel_render {panel} failed: {json.dumps(r)[:400]}")
            data = base64.b64decode(next(c for c in r["content"] if c["type"] == "image")["data"])
            out = self.capture_dir / (name + "-panel.png")
            out.write_bytes(data)
            paths.append(str(out))
        self.result.setdefault("captures", {})[name] = paths

    def differs(self, a, b, min_pixels, tolerance=24):
        """The count of pixels whose color differs between two captures by more than `tolerance` in a channel."""
        before, after = self.images[a], self.images[b]
        if before.shape[:2] != after.shape[:2]:
            raise Fail(f"the captures {a} and {b} differ in size")
        n = changed_pixels(before, after, tolerance)
        if n < min_pixels:
            raise Fail(f"only {n} pixels differ between the captures {a} and {b}, fewer than {min_pixels}")
        return n

    def capture_scene_change(self, a, b, min_pixels, program):
        before = self.images[a]
        h, w = before.shape[:2]
        # The world panel fills the page here. Compare its interior without the app chrome.
        scene = (slice(h // 5, 4 * h // 5), slice(w // 10, 9 * w // 10))
        base_rgb = before[scene][..., :3]

        def drawn():
            self.capture(b)
            after = self.images[b]
            if before.shape[:2] != after.shape[:2]:
                raise Fail(f"the captures {a} and {b} differ in size")
            rgb = after[scene][..., :3]
            # RdBu points add light blue pixels. The Viridis colors of the model boxes
            # in _watch_run.py have a blue channel of at most 141 in RGB8.
            red, green, blue = rgb.transpose(2, 0, 1)
            points = (blue > 141) & (blue > green) & (green > red)
            if (points & (rgb != base_rgb).any(axis=2)).any():
                count = changed_pixels(base_rgb, rgb)
                return count if count >= min_pixels else None
            return None

        return self.until(f"the geometry from {program} appears in the scene", drawn, program=program)

    def yellow(self, name):
        """The count of pixels in the yellow and orange range that the material piece draws, in the lower left
        quarter of the frame, where the points of the geometry program are and the yellow outline of a module is
        not."""
        im = self.images[name].astype(int)
        im = im[im.shape[0] // 2:, :im.shape[1] // 2]
        return int(((im[..., 0] > 200) & (im[..., 1] > 120) & (im[..., 2] < 90)).sum())

    # -- the steps --------------------------------------------------------------------------------------
    def file_hashes(self):
        files = [Path(self.app), Path(self.mcp_path)] + package_files()
        return {str(f): sha256(f) for f in files}

    def toggle(self, w):
        m = self.mcp
        pts = m.body("intervene_points", {})
        names = [p.get("point") for p in pts.get("points", [])]
        if w["point"] not in names:
            raise Fail(f"intervene_points lacks {w['point']}: {names[:20]}")
        # Ablation leaves only the classifier bias. Uniform predictions on ten digits have loss log(10).
        ready_loss = math.log(10) / w["raise_factor"]
        while True:
            base = self.losses()[-LOSS_SAMPLES:]
            if len(base) == LOSS_SAMPLES and all(loss < ready_loss for _, loss in base):
                break
            self.run_pause("step")
        self.read_events()
        before = self.cursor
        m.body("intervene_set", {"point": w["point"], "op": "ablate"})
        on = self.event("the ablation applied", {"kind": "run", "change": "intervene", "point": w["point"],
                                                 "op": "ablate"}, after=before)
        on_step = on.get("step") or self.step_of_run()
        during = self.loss_after(on_step)
        self.capture(w["capture"])
        self.read_events()
        before = self.cursor
        m.body("intervene_clear", {"point": w["point"]})
        off = self.event("the ablation cleared", {"kind": "run", "change": "intervene", "point": w["point"],
                                                  "op": None}, after=before)
        off_step = off.get("step") or self.step_of_run()
        after = self.loss_after(off_step)
        mean = lambda xs: sum(v for _, v in xs) / len(xs)
        res = {"mean_before": mean(base), "mean_during": mean(during), "mean_after": mean(after),
               "on_step": on_step, "off_step": off_step}
        self.result["toggle"] = res
        if not res["mean_during"] > w["raise_factor"] * res["mean_before"]:
            raise Fail(f"the loss did not rise by {w['raise_factor']} times under the ablation: {res}")
        if not res["mean_after"] < w["return_factor"] * res["mean_during"]:
            raise Fail(f"the loss did not fall below {w['return_factor']} of its ablated value after the "
                       f"release: {res}")

    def with_wgsl(self, s, args):
        if "wgsl_file" in s:
            args["wgsl"] = (self.programs_dir / s["wgsl_file"]).read_text()
        if "piece_files" in s:
            # A piece as the agent writes it: the manifest's keys and its WGSL files, each edit of
            # `piece_edit` (a file and an [old, new] pair) applied, as an agent's typo is.
            files = s["piece_files"]
            piece = json.loads((self.programs_dir / files["manifest"]).read_text())
            piece["files"] = {k: (self.programs_dir / v).read_text() for k, v in files.items() if k != "manifest"}
            for part, (old, new) in s.get("piece_edit", {}).items():
                if old not in piece["files"][part]:
                    raise Fail(f"the edit of {part} finds no {old!r}")
                piece["files"][part] = piece["files"][part].replace(old, new)
            args["piece"] = piece
        return args

    def step(self, s, app_output):
        name = s["step"]
        m = self.mcp
        if "hash" in s:
            self.hashes[s["hash"]] = self.file_hashes()
            self.result["hashed_files"] = len(self.hashes[s["hash"]])
            return
        if "hash_same" in s:
            before, now = self.hashes[s["hash_same"]], self.file_hashes()
            changed = sorted(set(before) ^ set(now)) + [f for f in before if f in now and before[f] != now[f]]
            if changed:
                raise Fail(f"the SHA-256 of these files changed: {changed}")
            self.result["unchanged_files"] = len(now)
            return
        if "wait_attached" in s:
            self.run = s["wait_attached"]["run"]
            self.until("the run is running and attached",
                       lambda: (lambda r: r and r["state"] == "running" and r.get("attached"))(
                           self.runs().get(self.run)))
            return
        if "steps_grow" in s:
            program = s.get("program")
            first = self.until("a first step", self.step_of_run, program=program)
            later = self.until("the step grows",
                               lambda: (step := self.step_of_run()) > first and step, program=program)
            self.result[name] = {"first": first, "later": later}
            return
        if "record_pids" in s:
            found = pids_of(self.ws / s["record_pids"])
            if not found:
                raise Fail(f"{name}: no process runs {s['record_pids']}")
            self.pids.update(found)
            self.result[name] = sorted(self.pids)
            return
        if "wait_program" in s:
            w = s["wait_program"]

            def published(after=None):
                status = self.status(w["id"])
                if not status or status.get("state") not in w["states"]:
                    return None
                step = status.get("last_step")
                return status if step is not None and (after is None or step > after) else None

            first = self.until(f"{w['id']} publishes its output", published, program=w["id"])
            if self.run_state()["state"] == "paused":
                self.run_pause("step")
            st = self.until(f"{w['id']} publishes a later step", lambda: published(first["last_step"]),
                            program=w["id"])
            self.result[name] = st
            return
        if "wait_event" in s:
            try:
                self.result[name] = self.event(name, s["wait_event"])
            except Fail as e:
                seen = [ev for ev in self.events if ev.get("kind") == "program"][-8:]
                raise Fail(f"{e}; the last program events {seen}") from e
            return
        if "wait_draw" in s:
            self.result[name] = self.wait_draw(s["wait_draw"]["id"])
            return
        if "piece_budget" in s:
            # Check the memory use and running state of both halves.
            pid = s["piece_budget"]["id"]
            st = self.status(pid) or {}
            draw = st.get("draw") or {}
            if st.get("kind") != "piece" or st.get("host") != "script" or st.get("state") != "running":
                raise Fail(f"{name}: {pid} is not a running piece in the script: {json.dumps(st)[:600]}")
            if not isinstance(st.get("every"), int) or st["every"] < 1:
                raise Fail(f"{name}: the cadence N of {pid} is {st.get('every')!r}")
            for half, d in (("derive", st), ("draw", draw)):
                mem, limit = d.get("memory_bytes"), d.get("memory_limit_bytes")
                if not isinstance(mem, int) or mem <= 0 or (limit and mem > limit):
                    raise Fail(f"{name}: the {half} half of {pid} holds {mem!r} bytes against {limit!r}")
            if draw.get("state") != "running":
                raise Fail(f"{name}: the draw half of {pid} is {draw.get('state')!r}: {json.dumps(draw)[:400]}")
            self.result[name] = {"every": st.get("every"), "memory_bytes": st.get("memory_bytes"),
                                 "draw_memory_bytes": draw.get("memory_bytes")}
            return
        if "wait_catalog" in s:
            self.until(f"{s['wait_catalog']} is in the catalog",
                       lambda: not m.call("catalog_describe", {"id": s["wait_catalog"]}).get("isError"),
                       program=s.get("program"))
            return
        if "wait_scene" in s:
            wait_scene(app_output, s["wait_scene"]["panel"])
            return
        if "wait_panel_data" in s:
            panel = s["wait_panel_data"]["panel"]

            def has_data():
                r = m.call("panel_data", {"panel": panel})
                return bool(((r.get("structuredContent") or {}).get("data") or {})) and not r.get("isError")
            self.until(f"panel {panel} has data", has_data, program=s.get("program"))
            return
        if "capture" in s:
            self.capture(s["capture"], s.get("panel"))
            return
        if "differs" in s:
            w = s["differs"]
            self.result[name] = self.differs(w["a"], w["b"], w["min_pixels"])
            return
        if "capture_scene_change" in s:
            w = s["capture_scene_change"]
            self.result[name] = self.capture_scene_change(w["a"], w["b"], w["min_pixels"], w["program"])
            return
        if "yellow_gain" in s:
            w = s["yellow_gain"]
            before, after = self.yellow(w["before"]), self.yellow(w["after"])
            self.result[name] = {"before": before, "after": after}
            if after < w["min_after"] or before * w["ratio"] > after:
                raise Fail(f"the material piece did not change the look: {before} yellow pixels before, "
                           f"{after} after (at least {w['min_after']}, and {w['ratio']} times the first)")
            return
        if "expect_error" in s:
            w = s["expect_error"]
            r = m.call(w["tool"], self.with_wgsl(w, dict(w["arguments"])))
            text = json.dumps(r)
            if not r.get("isError") or w["code"] not in text:
                m.check_compiler(r)
                raise Fail(f"{name}: expected the error {w['code']}, got {text[:600]}")
            for word in w.get("names", []):
                if word not in text:
                    raise Fail(f"{name}: the error {w['code']} does not name {word}: {text[:600]}")
            self.result[name] = {"code": w["code"], "message": text[:400]}
            return
        if "no_status" in s:
            if self.status(s["no_status"]) is not None:
                raise Fail(f"{name}: the refused program {s['no_status']} is in program.status")
            return
        if "status_fields" in s:
            w = s["status_fields"]
            st = self.status(w["id"])
            if not st:
                raise Fail(f"{name}: program.status has no {w['id']}")
            if not isinstance(st.get("every"), int) or st["every"] < w["every_min"]:
                raise Fail(f"{name}: the cadence N is {st.get('every')!r}, expected at least {w['every_min']}")
            mem, limit = st.get("memory_bytes"), st.get("memory_limit_bytes")
            if not mem or mem <= 0 or (limit and mem > limit):
                raise Fail(f"{name}: memory in use {mem!r} against the limit {limit!r}")
            self.result[name] = {k: st.get(k) for k in ("every", "memory_bytes", "memory_limit_bytes", "runs")}
            return
        if "toggle" in s:
            self.toggle(s["toggle"])
            return
        if "wait_exit" in s:
            self.wait_run_exit(s["wait_exit"])
            return
        if "no_children" in s:
            left = [p for p in sorted(self.pids) if alive(p)]
            if left:
                raise Fail(f"child processes are left after the run exited: {left}")
            return
        if s.get("tool") == "run_pause":
            self.run_pause(s["arguments"]["op"])
            return
        args = self.with_wgsl(s, dict(s.get("arguments", {})))
        if s["tool"] == "run_start":
            args["args"] = [*args.get("args", []), "--device", GPU]
        r = m.call(s["tool"], args)
        if r.get("isError"):
            m.check_compiler(r)
            raise Fail(f"{name}: {s['tool']} answered an error: {json.dumps(r)[:800]}")
        body = r.get("structuredContent", {})
        if "expect_run" in s:
            run = body.get("run", {})
            for k, v in s["expect_run"].items():
                if run.get(k) != v:
                    raise Fail(f"{name}: run {k} is {run.get(k)!r}, expected {v!r}")


def read_transcript(path):
    steps = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        step = json.loads(line)
        obsolete = {"passes", "slow_pass", "wait_state"}.intersection(step)
        if obsolete:
            raise Fail(f"{path}:{number}: obsolete transcript fields {', '.join(sorted(obsolete))}. "
                       "Use the current gpu_programs/transcript.jsonl as the migration example. "
                       "Wait for program output, training progress, and run exit.")
        steps.append(step)
    return steps


def run(a):
    steps = read_transcript(Path(a.transcript))
    work = Path(a.work).resolve()
    for exe in (a.app, a.mcp):
        if not exe or not Path(exe).exists():
            raise Skip(f"{exe or 'a program'} is not built")
    env = {k: v for k, v in os.environ.items()
           if k not in ("CALIPER_API", "CALIPER_AUTOLAUNCH", "CALIPER_EXIT_AFTER", "CALIPER_INSTRUMENT_PATH")
           and not k.startswith("CALIPER_RUN_")}
    env["PYTHONPATH"] = str(ROOT / "python") + os.pathsep + env.get("PYTHONPATH", "")
    pre = subprocess.run([a.python, "-c", "import numpy, torch, torchvision, caliper, caliper._netio, caliper._producer"],
                         env=env, capture_output=True, text=True)
    if pre.returncode != 0:
        why = pre.stderr.strip().splitlines()[-1] if pre.stderr.strip() else "an import failed"
        raise Skip(f"torch, torchvision, numpy, the native network sender or the producer module is missing: {why}")
    check_gpu(a.python, env, Skip, Fail, missing="this machine has no Metal device for torch")
    if work.exists():
        subprocess.run(["rm", "-rf", str(work)], check=True)
    (work / "data").mkdir(parents=True)
    (work / "user").mkdir()
    ws = work / "workspace"
    ws.mkdir()
    (ws / "train.py").write_text((ROOT / "python" / "caliper" / "examples" / "mnist.py").read_text())
    mnist_data = Path(
        os.environ.get("CALIPER_MNIST_DATA_DIR", str(Path.home() / ".cache" / "caliper" / "mnist"))
    ).expanduser()
    env.update({"CALIPER_AGENT_OFFLINE": "1", "CALIPER_HIDDEN": "1", "CALIPER_DATA_DIR": str(work / "data"),
                "CALIPER_USER_INSTRUMENTS_DIR": str(work / "user"), "CALIPER_WINDOW_SIZE": "1280x800",
                "CALIPER_WORKSPACE": str(ws), "CALIPER_RUN_PYTHON": a.python,
                "CALIPER_MNIST_DATA_DIR": str(mnist_data)})
    decisions = work / "approvals.txt"
    decisions.write_text("\n".join(APPROVALS) + "\n")
    procs = []
    own = set()
    check = None
    try:
        app_env = dict(env, CALIPER_TEST_APPROVALS=str(decisions))
        scene_steps = [f"panel {s['wait_scene']['panel']}" for s in steps if "wait_scene" in s]
        if scene_steps:
            app_env["CALIPER_TEST_UI"] = "; ".join(scene_steps)
        app = subprocess.Popen([a.app, "--hidden", "--api", "--api-port", "0"], env=app_env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        procs.append(app)
        output = app_ready(app, work)
        mcp = Mcp([a.mcp, "--api-file", str(work / "data" / "api.json")], env)
        procs.append(mcp.p)
        mcp.request("server/discover", {})
        check = Check(mcp, ws, work, a.capture_dir, HERE)
        check.process = app
        check.app, check.mcp_path = a.app, a.mcp
        own.update(p.pid for p in procs)   # the app and caliper-mcp end too
        check.result["processes"] = sorted(own)
        for s in steps:
            check.step(s, output)
        return check.result
    finally:
        for p in reversed(procs):
            try:
                if p.stdin:
                    p.stdin.close()
            except OSError:
                pass
            stop(p)
        if check is not None:   # the app is gone: no child it started may remain
            left = [pid for pid in sorted(check.pids | own) if alive(pid)]
            for pid in left:
                print(f"a child process is left after the app ended: {pid}", file=sys.stderr)
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
            if left and sys.exc_info()[0] is None:
                raise Fail(f"child processes are left: {left}")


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
        print(f"caliper_gpu_programs_acceptance skipped: {e}")
        return 1 if os.environ.get("CALIPER_REQUIRE_GPU") == "1" else SKIP
    except Fail as e:
        print(f"caliper_gpu_programs_acceptance FAILED: {e}")
        return 1
    print(json.dumps(res, indent=2, default=str))
    print("caliper_gpu_programs_acceptance passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
