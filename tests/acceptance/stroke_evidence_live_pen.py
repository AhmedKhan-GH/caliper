#!/usr/bin/env python3
"""Exercise real MNIST Stroke Evidence motion in the signed stock Mac app."""
from __future__ import annotations

import argparse
from contextlib import closing
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import select
import struct
import subprocess
import sys
import tempfile

from stroke_evidence_proof import (
    DRAG_POINTS, DRAG_STEPS, RELEASE_POINT, ProofError, check_display,
    check_input, check_lane, check_release_ink, has_tail_ink, motion_pair,
    pad_replay, shown_result, stroke_events,
)


ROOT = Path(__file__).resolve().parents[2]
SUITE = "caliper_stroke_evidence_live_pen_acceptance"
STOCK_STEPS = 400
STOCK_ARGS = ["--mode", "app", "--lr", "0.1", "--probe-every", "2", "--steps", "400", "--seed", "1"]
STOCK_TABS = ["class_separation", "decision_boundary", "digit_occlusion", "spatial_robustness", "stroke_evidence"]
# The recorded gesture used 1440 by 900 logical units. The stock DesktopZoom
# factor is 1.2 window points per logical unit.
WINDOW_SIZE = "1728x1080"
EVAL_EVENTS = ("pen.queue", "pen.send", "pen.receive", "pen.checkpoint", "pen.full", "pen.sync.full",
               "pen.occlusion", "pen.sync.occlusion", "pen.copy", "pen.stage", "pen.sender", "pen.receiver", "pen.ready")


def ui_script(comparison, work):
    # The app changes directories on launch. The UI driver reads the touch
    # filename as one word and separates commands with semicolons.
    if not work.is_absolute() or any(c.isspace() or c == ";" for c in str(work)):
        raise ProofError("UI markers need an absolute work path without whitespace or semicolons")
    script = [
        "patience event", "setup until offered", "setup skip cli", "setup install python",
        "setup until done", "setup install feature examples", "setup until done", "setup dismiss",
        "click section:demos", "click demo:mnist", "click demo-launch:mnist", "page blueprint",
    ]
    if comparison == "solo":
        script += ["tabs stroke_evidence"]
    else:
        script += [f"tabs {','.join(STOCK_TABS)}", "tab class_separation", "cards 0", "click tab:stroke_evidence"]
    script += ["tab stroke_evidence", "pen ready", f"touch {work / 'booted'}"]
    panel = "panel:draw_pad"
    a, b, c = [f"{panel} {x} {y}" for x, y in DRAG_POINTS]
    release_x, release_y = RELEASE_POINT
    for phase in ("live", "finished"):
        script += [
            f"wait-file {work / (phase + '-go')}", "pen ready", f"pen {phase}",
            f"drag {a} to {b} then {c} steps {DRAG_STEPS} hold",
            f"release {panel} {release_x} {release_y}", "leave",
            f"wait-file {work / (phase + '-settled')}", "pen off",
        ]
        if phase == "live":
            script += ["pen scrub", f"touch {work / 'scrub-ready'}", f"wait-file {work / 'scrub-done'}",
                       "pen off", "click ui:draw_pad:Clear", "leave"]
            if comparison == "stock":
                script += ["click tab:class_separation", "tab class_separation",
                           "click tab:stroke_evidence", "tab stroke_evidence", "pen ready"]
            script += [f"touch {work / 'finished-ready'}"]
    return "; ".join([*script, "quit"])


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def mps_available():
    probe = subprocess.run(
        [sys.executable, "-I", "-c",
         "import torch; print('available' if torch.backends.mps.is_available() else 'absent')"],
        capture_output=True, text=True, check=False,
    )
    result = probe.stdout.strip()
    if probe.returncode or result not in {"available", "absent"}:
        raise ProofError(f"PyTorch MPS probe failed (exit {probe.returncode})")
    return result == "available"


def staged_paths(staged, comparison):
    bundle = staged.resolve()
    macos = bundle / "Contents/MacOS"
    resources = bundle / "Contents/Resources"
    wheels = sorted((resources / "python").glob("caliper-*.whl"))
    app, mcp = macos / "caliper", macos / "caliper-mcp"
    if len(wheels) != 1 or not app.is_file() or not mcp.is_file():
        raise ProofError("the signed stage must include the app, MCP and exactly one Caliper wheel")
    signed = subprocess.run(["codesign", "--verify", "--deep", "--strict", str(bundle)],
                            capture_output=True, check=False)
    if signed.returncode:
        raise ProofError("deep strict verification of the staged app signature failed")
    instruments = resources / "examples/mnist/instruments"
    tabs = sorted(path.name for path in instruments.iterdir() if path.is_dir())
    expected = ["stroke_evidence"] if comparison == "solo" else STOCK_TABS
    if tabs != expected:
        raise ProofError("the staged MNIST instruments do not match the requested condition")
    return app, mcp, wheels[0], tabs


def app_environment(work, captures, data_dir, script):
    # Preserve the prepared runtime cache and tool path without forwarding
    # developer overrides, service credentials, or inherited trace paths.
    permitted = ("HOME", "PATH", "TMPDIR", "LANG", "LC_ALL", "UV_BIN", "UV_CACHE_DIR")
    env = {key: os.environ[key] for key in permitted if key in os.environ}
    env.update(
        CALIPER_AGENT_OFFLINE="1", CALIPER_HIDDEN="1", CALIPER_TEST_NO_WINDOW="1", CALIPER_TEST_RUN="1",
        CALIPER_DATA_DIR=str(work / "data"), CALIPER_USER_INSTRUMENTS_DIR=str(work / "user"),
        CALIPER_MNIST_DATA_DIR=str(data_dir), CALIPER_WINDOW_SIZE=WINDOW_SIZE,
        CALIPER_TEST_APPROVALS=str(work / "approvals.txt"),
        CALIPER_FRAME_LOG=str(captures / "frames.tsv"), CALIPER_LOAD_LOG=str(captures / "load.tsv"),
        CALIPER_TEST_BLUEPRINT_UI=script, CALIPER_TEST_BLUEPRINT_UI_SHOTS=str(captures),
        PYTHONDONTWRITEBYTECODE="1", UV_OFFLINE="1", UV_PYTHON_DOWNLOADS="never",
    )
    return env


class Trace:
    """Read complete appended frames and wait for file or app exit events."""

    def __init__(self, queue, app, work, captures, app_log):
        self.queue, self.app, self.work = queue, app, work
        self.log_read = app_log.open()
        self.rows = {}
        self.frames = (captures / "frames.tsv").open()
        self.columns = None
        files = (self.log_read.fileno(), self.frames.fileno(), os.open(work, os.O_RDONLY))
        self.start_dir = files[-1]
        try:
            events = [
                select.kevent(fd, filter=select.KQ_FILTER_VNODE,
                              flags=select.KQ_EV_ADD | select.KQ_EV_CLEAR, fflags=select.KQ_NOTE_WRITE)
                for fd in files
            ]
            events.append(select.kevent(app.pid, filter=select.KQ_FILTER_PROC,
                                       flags=select.KQ_EV_ADD | select.KQ_EV_CLEAR, fflags=select.KQ_NOTE_EXIT))
            self.queue.control(events, 0)
        except BaseException:
            self.close()
            raise

    def close(self):
        os.close(self.start_dir)
        self.frames.close()
        self.log_read.close()

    def drain(self):
        for line in self.log_read:
            if line.startswith("[ui] stopped:"):
                raise ProofError("the hidden UI script stopped; see the private app log")
        while True:
            offset = self.frames.tell()
            line = self.frames.readline()
            if not line.endswith("\n"):
                self.frames.seek(offset)
                break
            if self.columns is None:
                self.columns = line.rstrip("\n").split("\t")
                if "pen" not in self.columns:
                    raise ProofError("the staged app does not expose the hidden pen frame trace")
                continue
            if line.startswith("# the log stops"):
                raise ProofError("the ordinary frame cap truncated the pen trace")
            row = dict(zip(self.columns, line.rstrip("\n").split("\t"), strict=True))
            frame = json.loads(row["pen"])
            if frame:
                frame.update(frame=int(row["frame"]), pointer=[float(row["mouse_x"]), float(row["mouse_y"])],
                             sources=json.loads(row["sources"]), drawable=row["drawable"] == "1")
                self.rows.setdefault(frame["phase"], []).append(frame)

    def until(self, description, ready):
        print(f"Waiting for {description}", flush=True)
        while True:
            self.drain()
            if result := ready():
                return result
            if self.app.poll() is not None:
                raise ProofError(f"the app exited before {description}")
            self.queue.control(None, 1)

    def marker(self, name):
        return self.until(name, lambda: (self.work / name).is_file())

    def stroke(self, phase, *, retained=None):
        (self.work / f"{phase}-go").touch()
        expected = "running" if phase == "live" else "finished"

        def release():
            frames = self.rows.get(phase, [])
            if any(["button", 0, False] in frame["events"] for frame in frames):
                return frames
            return None

        frames = self.until(f"the {phase} pointer-up event", release)
        press, tail, last_move, up, endpoint = stroke_events(frames)
        if any(frame["run_state"] != expected or not frame["cursor_live"]
               or (phase == "finished" and frame["run_step"] != STOCK_STEPS)
               for frame in frames if press <= frame["frame"] <= up):
            raise ProofError(f"{phase}: pointer motion did not run on the expected stock model state")

        initial = frames[0]["submitted"]
        revisions, requests, first = check_lane(frames, initial, up, retained=retained)
        if not any(tail <= revisions[requests[identity]["revision"]]["frame"]
                   and has_tail_ink(revisions[requests[identity]["revision"]])
                   and frame["frame"] < last_move for identity, frame in first.items()):
            raise ProofError(f"{phase}: no input from the final moving segment reached the display")
        before_release = next(frame for frame in frames if frame["frame"] == up - 1)

        def settled():
            frame = frames[-1]
            if frame["frame"] <= up or frame["gesture"] or frame["pointer"] != [-1, -1]:
                return None
            if frame["run_state"] != expected or not frame["cursor_live"]:
                raise ProofError(f"{phase}: the model left the required state before settlement")
            if frame["active"] or frame["waiting"] is not None:
                return None
            if frame["revision"] <= before_release["revision"] or not frame["displayed"]:
                raise ProofError(f"{phase}: release ink did not settle")
            return frame

        final = self.until(f"the {phase} settled display", settled)
        if final["run_state"] != expected or not final["cursor_live"]:
            raise ProofError(f"{phase}: the model left the required state before settlement")
        canvas = final["panels"]["draw_pad"]["canvases"]["digit_pad"]
        check_release_ink(before_release["raw"], final["raw"], endpoint, canvas)
        (self.work / f"{phase}-settled").touch()
        return press, tail, last_move, up, final


def wait_stock_run(trace, session, state, run_id=None):
    def current():
        runs = session.call("run_list").get("runs", [])
        if any(run.get("managed") and run["state"] in ("error", "failed", "stopped") for run in runs):
            raise ProofError("the stock training process failed; see its private output log")
        attached = [run for run in runs if run.get("attached")]
        if len(attached) > 1:
            raise ProofError("more than one model is attached")
        if not attached:
            if run_id is not None:
                raise ProofError("the stock model detached")
            return None
        run = attached[0]
        if not run["managed"] or Path(run["script"]).name != "mnist.py" or run["args"] != STOCK_ARGS:
            raise ProofError("the attached run does not match the stock MNIST launch")
        if run_id is not None and run["id"] != run_id:
            raise ProofError("the attached stock model changed")
        if run["state"] in ("error", "failed", "stopped") or state == "running" and run["state"] == "finished":
            raise ProofError(f"the stock model did not enter {state}")
        # ModelRunner can report running as soon as the connection opens.
        # The recorded stroke starts after the first training checkpoint.
        step = run.get("step") or 0
        if run["state"] == state and (step == STOCK_STEPS if state == "finished" else step >= 1):
            return run["id"]
        if run["state"] == "finished":
            raise ProofError("the stock training run did not complete all 400 steps")
        return None

    print(f"Waiting for the stock model in {state}", flush=True)
    cursor = 0
    while True:
        trace.drain()
        if result := current():
            return result
        if trace.app.poll() is not None:
            raise ProofError(f"the app exited before the model entered {state}")
        cursor = session.call("events_wait", {"cursor": cursor}).get("cursor", cursor)


def control_scrub(trace, session, live_final):
    trace.marker("scrub-ready")
    identity, step = shown_result(live_final)
    # Select an earlier retained result when the stroke spans checkpoints.
    # At one checkpoint, the retained entry is the latest accepted result.
    for frame in reversed(trace.rows["live"]):
        earlier_id, earlier_step = shown_result(frame)
        if earlier_id and earlier_step < step:
            identity, step = earlier_id, earlier_step
            break
    session.call("cursor_set", {"step": step})

    def at_cursor(live, result, position):
        rows = trace.rows.get("scrub", [])
        for frame in rows:
            if frame["submitted"] != live_final["submitted"] or frame["active"]:
                raise ProofError("the control scrub sent another evaluation")
            shown_result(frame)
        if rows:
            frame = rows[-1]
            if (frame["cursor_live"] is live and (live or frame["cursor_step"] == position)
                    and frame["displayed"] == result and not frame["sources"]["draw_pad"]["held"]):
                return frame
        return None

    held = trace.until("the retained result at the held cursor", lambda: at_cursor(False, identity, step))
    session.call("cursor_set", {"live": True})
    restored = trace.until("the settled result after return to live",
                           lambda: at_cursor(True, live_final["displayed"], None))
    (trace.work / "scrub-done").touch()
    return held, restored


def readback_path(captures, frame):
    name = f"pen-{frame['frame']}.bgra"
    path = captures / name
    if (not frame["drawable"] or frame["image"] != name or not path.is_file()
            or path.stat().st_size != 4 * frame["size"][0] * frame["size"][1]):
        raise ProofError(f"frame {frame['frame']}: missing or incomplete Metal readback")
    return path


def image_for(captures, frame):
    from PIL import Image

    path = readback_path(captures, frame)
    rgba = Image.frombytes("RGBA", tuple(frame["size"]), path.read_bytes(), "raw", "BGRA")
    return rgba.convert("RGB")


def timing_records(path):
    records = {}
    with path.open(newline="") as stream:
        rows = csv.reader(stream, delimiter="\t")
        for stage, item, start, end, step, pid, thread in rows:
            if stage.startswith("pen."):
                records.setdefault(item, {}).setdefault(stage, []).append({
                    "start_ns": int(start), "end_ns": int(end), "step": int(step),
                    "pid": int(pid), "thread": int(thread),
                })
    return records


def verify(captures, trace, bounds, scrub, *, stock_return=False):
    timings = timing_records(captures / "load.tsv")
    report = {}
    with (captures / "pen.f32").open("rb") as tensors:
        def read(entry):
            count = entry["count"]
            if count != math.prod(entry["shape"]):
                raise ProofError("displayed tensor does not match its recorded shape")
            tensors.seek(entry["offset"])
            data = tensors.read(4 * count)
            if len(data) != 4 * count:
                raise ProofError("displayed tensor is missing from pen.f32")
            # Keep the frozen activations compact while comparing later replays.
            return memoryview(data).cast("f") if sys.byteorder == "little" else struct.unpack(f"<{count}f", data)

        for phase, (press, tail, last_move, up, final) in bounds.items():
            frames = trace.rows[phase]
            retained = bounds["live"][-1] if stock_return and phase == "finished" else None
            revisions, requests, first = check_lane(frames, frames[0]["submitted"], retained=retained)
            indexed = {frame["frame"]: frame for frame in frames}
            readbacks = []
            samples, eval_timings, verified = [], {}, {}
            if retained and frames[0]["displayed"]:
                identity = retained["displayed"]
                verified[identity] = training_results[identity]
            queued = {identity for identity, stages in timings.items()
                      if any(frames[0]["input_ns"] <= e["start_ns"] <= frames[-1]["submit_ns"]
                             for e in stages.get("pen.queue", []))}
            if queued != requests.keys():
                raise ProofError(f"{phase}: frame admissions do not match the actual queue")
            pad = None
            for frame in frames:
                identity = frame["displayed"]
                if frame["frame"] < press and any(frame["raw"]):
                    raise ProofError(f"{phase}: the pad changed before the press")
                pad = pad_replay(frame, pad, settled=frame["frame"] >= final["frame"])
                if frame["frame"] > final["frame"] and (
                    identity != final["displayed"] or frame["revision"] != final["revision"] or frame["active"]
                ):
                    raise ProofError(f"{phase}: a settled display changed before the capture ended")
                request = requests.get(identity)
                if identity and not request:
                    request = verified[identity][0]
                sample = check_display(image_for(captures, frame), frame, request, read, verified, pad)
                readbacks.append(frame["image"])
                if first.get(identity) is frame:
                    edit = revisions[request["revision"]]
                    samples.append((frame["frame"], edit["frame"], has_tail_ink(edit), *sample))
            for identity, request in requests.items():
                edit = revisions[request["revision"]]
                shown = first.get(identity)
                events = timings.get(identity, {})
                queue = events.get("pen.queue", [])
                if len(queue) != 1:
                    raise ProofError(f"{phase}: each admitted evaluation needs one queue event")
                submitted = queue[0]["start_ns"]
                row = {
                    "edit_frame": edit["frame"], "submitted_frame": request["frame"],
                    "shown_frame": shown["frame"] if shown else None,
                    "events": events, "missing_events": [stage for stage in EVAL_EVENTS if stage not in events],
                    "step": request.get("step"),
                }
                if shown:
                    step = request["step"]
                    if any(event["step"] != step for event in events.get("pen.checkpoint", [])):
                        raise ProofError(f"{phase}: model checkpoint does not match the displayed step")
                    row["checkpoint_kind"] = ("finished" if phase == "finished" else "initial" if step == 0
                                              else "probe" if step == 1 or step % 2 == 0 else "ordinary")
                    row["queue_to_display_ns"] = shown["submit_ns"] - submitted
                    acceptance = [event for event in timings.get(str(request["revision"]), {}).get("pen.edit", [])
                                  if frames[0]["input_ns"] <= event["end_ns"] <= submitted]
                    if acceptance:
                        row["edit_to_display_ns"] = shown["submit_ns"] - acceptance[-1]["end_ns"]
                    if row["queue_to_display_ns"] < 0:
                        raise ProofError(f"{phase}: queue and display clocks are out of order")
                eval_timings[identity] = row
            motion = motion_pair(samples, tail, last_move, press)
            settled_id = final["displayed"]
            if settled_id != next(reversed(requests)) or settled_id not in verified:
                raise ProofError(f"{phase}: newest admitted result did not settle")
            request = requests[settled_id]
            if request["revision"] != final["revision"]:
                raise ProofError(f"{phase}: the release revision did not reach the displayed result")
            check_input(final["raw"], request["input"])
            image_for(captures, final).save(captures / f"{phase}-settled.png")
            for index, number in enumerate(motion, 1):
                image_for(captures, indexed[number]).save(captures / f"{phase}-motion-{index}.png")
            if phase == "live":
                training_results = verified
                live_pad = pad
            report[phase] = {
                "press_frame": press, "tail_frame": tail, "last_move_frame": last_move,
                "release_frame": up, "settled_frame": final["frame"], "motion_frames": motion,
                "press_to_release_ns": indexed[up]["input_ns"] - indexed[press]["input_ns"],
                "release_to_final_result_ns": first[settled_id]["submit_ns"] - indexed[up]["input_ns"],
                "app_cpu_us_through_release": indexed[up]["cpu_us"] - indexed[press]["cpu_us"],
                "readbacks": readbacks, "evaluations": eval_timings,
                "render_events": {str(number): {stage: events for stage, events in timings[str(number)].items()
                                                if stage != "pen.edit"}
                                  for number in indexed if str(number) in timings},
            }

        live_final = bounds["live"][-1]
        pad = live_pad
        previous = None
        for frame in trace.rows["scrub"]:
            if previous and frame["frame"] != previous["frame"] + 1:
                raise ProofError("display trace has a gap during the control scrub")
            previous = frame
            if frame["submitted"] != live_final["submitted"] or frame["active"] or frame["waiting"] is not None:
                raise ProofError("the control scrub sent another evaluation")
            if frame["raw"] != live_final["raw"] or frame["revision"] != live_final["revision"]:
                raise ProofError("the control scrub changed the live ink")
            pad = pad_replay(frame, pad)
            held = not pad["cursor_live"]
            selected = scrub[0] if held else live_final
            request = training_results[selected["displayed"]][0]
            check_display(image_for(captures, frame), frame, request, read, training_results, pad)
            if (frame is scrub[0] and not held) or (frame is scrub[1] and held):
                raise ProofError("the control scrub did not display the requested pad")
        for label, frame in zip(("held", "restored"), scrub):
            identity, _ = shown_result(frame)
            image_for(captures, frame).save(captures / f"scrub-{label}.png")
            report[f"scrub_{label}"] = {"frame": frame["frame"], "id": identity,
                                        "cursor_step": frame["cursor_step"]}
    return report


def drive(args):
    from PIL import Image  # noqa: F401  The verifier requires Pillow before the app starts.
    from agent_instrument import Fail, Mcp, Session, Skip, stop_proc

    app_path, mcp_path, wheel, tabs = staged_paths(args.staged, args.comparison)
    data_dir = args.data_dir.expanduser().resolve()
    raw_dir = data_dir / "MNIST/raw"
    names = [f"{prefix}-{kind}-idx{dimension}-ubyte" for prefix in ("train", "t10k")
             for kind, dimension in (("images", 3), ("labels", 1))]
    if not all((raw_dir / name).is_file() for name in names):
        raise ProofError("the four cached MNIST IDX files are required for the stock run")
    args.work.mkdir(mode=0o700, parents=True, exist_ok=True)
    args.capture_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="pen-", dir=args.work.resolve()))
    captures = Path(tempfile.mkdtemp(prefix="pen-", dir=args.capture_dir.resolve()))
    (work / "data").mkdir(mode=0o700)
    (work / "user").mkdir(mode=0o700)
    approvals = work / "approvals.txt"
    approvals.touch()
    script = ui_script(args.comparison, work)
    (captures / "gesture.txt").write_text(script + "\n")
    (captures / "frames.tsv").touch()
    (captures / "load.tsv").touch()
    env = app_environment(work, captures, data_dir, script)
    report = {
        "condition": args.comparison or "signed stock", "tabs": tabs,
        "source": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        "app_sha256": digest(app_path), "mcp_sha256": digest(mcp_path), "wheel_sha256": digest(wheel),
        "model": "mnist", "args": STOCK_ARGS, "mnist_sha256": {name: digest(raw_dir / name) for name in names},
    }
    (captures / "identity.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Private work run {work.name}, capture run {captures.name}", flush=True)
    app = mcp = trace = None
    app_log = work / "app.log"
    try:
        with app_log.open("x") as log, closing(select.kqueue()) as queue, (work / "mcp.jsonl").open("x") as transcript:
            app = subprocess.Popen([str(app_path), "--hidden", "--api", "--api-port", "0"],
                                   env=env, cwd=work, stdout=log, stderr=subprocess.STDOUT)
            (work / "app.pid").write_text(f"{app.pid}\n")
            trace = Trace(queue, app, work, captures, app_log)
            trace.marker("booted")
            api = work / "data/api.json"
            if not api.is_file():
                raise ProofError("the isolated app API did not start")
            mcp = Mcp([str(mcp_path), "--api-file", str(api)], env)
            mcp.request("server/discover", {})
            session = Session(mcp, approvals, captures, transcript)
            run_id = wait_stock_run(trace, session, "running")
            live = trace.stroke("live")
            scrub = control_scrub(trace, session, live[-1])
            trace.marker("finished-ready")
            wait_stock_run(trace, session, "finished", run_id)
            programs = session.call("program_status").get("programs", [])
            report["programs"] = sorted({program["id"] for program in programs})
            run_log = session.call("run_logs", {"run": run_id, "lines": 200})["lines"]
            if not any("device mps, torch " in line and "mode app" in line for line in run_log):
                raise ProofError("the stock trainer did not report app mode on MPS")
            report["device"] = "mps"
            stock_return = args.comparison == "stock"
            finished = trace.stroke("finished", retained=live[-1] if stock_return else None)
            trace.until("the hidden app to exit", lambda: app.poll() is not None)
            if app.wait() != 0:
                raise ProofError("the isolated app did not exit cleanly")
            trace.drain()
            report["proof"] = verify(captures, trace, {"live": live, "finished": finished}, scrub,
                                     stock_return=stock_return)
            (captures / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    except (Fail, Skip):
        raise ProofError("a private MCP session command failed") from None
    finally:
        if trace is not None:
            trace.close()
        if mcp is not None:
            stop_proc(mcp.p)
        stop_proc(app)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture_dir", nargs="?", type=Path, default=ROOT / "build/stroke-live-captures")
    parser.add_argument("--work", type=Path, default=ROOT / "build/stroke-live-work")
    parser.add_argument("--staged", type=Path, help="signed Caliper.app containing its matching wheel")
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get(
        "CALIPER_MNIST_DATA_DIR", Path.home() / ".cache/caliper/mnist")))
    parser.add_argument("--comparison", choices=("solo", "stock"), help="private hidden instrument comparison")
    parser.add_argument("--ctest", action="store_true")
    args = parser.parse_args()
    if sys.platform != "darwin":
        print(f"{SUITE} unavailable: requires the macOS Metal app")
        return 77 if args.ctest else 2
    try:
        if args.staged is None:
            raise ProofError("pass the signed app with --staged")
        if not mps_available():
            print(f"{SUITE} unavailable: PyTorch explicitly reported no MPS device")
            if os.environ.get("CALIPER_REQUIRE_GPU") == "1":
                return 1
            return 77 if args.ctest else 2
        previous_umask = os.umask(0o077)
        try:
            drive(args)
        finally:
            os.umask(previous_umask)
    except ProofError as error:
        print(f"{SUITE} FAILED: {error}", file=sys.stderr)
        return 1
    except (ImportError, KeyError, ValueError, OSError, subprocess.SubprocessError, struct.error) as error:
        print(f"{SUITE} FAILED: {type(error).__name__} in the private runner or trace", file=sys.stderr)
        return 1
    print(f"{SUITE} passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
