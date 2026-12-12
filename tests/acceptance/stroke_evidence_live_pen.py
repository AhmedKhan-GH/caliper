#!/usr/bin/env python3
"""Exercise Stroke Evidence with continuous ink on the real MNIST model."""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from class_separation_instrument import (
    AgentSession, DEFAULT_DATA_DIR, Fail, McpClient, ROOT, Skip,
    alive, find_built, inspect_png_rgba, pids_of, stop_proc,
)
from demo_run_again import CHILD_EXIT_WAIT_S, DEMO_STEPS, SKIP_CODE, SUITE_LIMIT_S, wait_marker
from mnist_exemplars import decode_values

PANELS = ("draw_pad", "conv_layers", "pool_inspector", "dense_layers", "evidence")
PRESENTATION_STATES = tuple(f"draw_presented_{panel}" for panel in PANELS[1:])


def drive(args):
    app_exe = args.app or find_built("caliper")
    mcp_exe = args.mcp or find_built("caliper-mcp")
    if not app_exe or not mcp_exe:
        raise Skip("the Caliper app or MCP binary is not built")
    env = {k: v for k, v in os.environ.items() if not k.startswith("CALIPER_RUN_")
           and k not in ("CALIPER_API", "CALIPER_AUTOLAUNCH", "CALIPER_EXIT_AFTER", "CALIPER_INSTRUMENT_PATH")}
    env["PYTHONPATH"] = str(ROOT / "python") + os.pathsep + env.get("PYTHONPATH", "")
    pre = subprocess.run([args.python, "-c", "import numpy,torch,torchvision,caliper,caliper._netio,caliper._producer"],
                         env=env, capture_output=True, text=True)
    if pre.returncode:
        raise Skip(f"Python runtime module missing: {pre.stderr[:300]}")
    if sys.platform == "darwin" and subprocess.run(
        [args.python, "-c", "import torch; raise SystemExit(0 if torch.backends.mps.is_available() else 3)"],
        env=env).returncode:
        raise Skip("this machine has no Metal device")
    if not (Path(args.data_dir).expanduser() / "MNIST" / "raw").exists():
        raise Skip("cached MNIST dataset is unavailable")
    work_root = Path(args.work).resolve()
    work_root.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="run-", dir=work_root))
    (work / "data").mkdir()
    (work / "user").mkdir()
    capture_root = Path(args.capture_dir).resolve()
    capture_root.mkdir(parents=True, exist_ok=True)
    captures = Path(tempfile.mkdtemp(prefix="run-", dir=capture_root))
    print(f"Stroke Evidence captures: {captures}", flush=True)
    approvals = work / "approvals.txt"
    approvals.write_text("")
    markers = work / "markers"
    markers.mkdir(exist_ok=True)
    actions = ["setup dismiss", f"patience {args.limit_s:g}", "click section:demos", "click demo:mnist",
               "click demo-launch:mnist", "page blueprint", "tab class_separation", "cards 0",
               "click tab:stroke_evidence", "tab stroke_evidence", f"touch {markers / 'booted'}"]
    # Replay the gesture recorded in P9's baseline-measurements.json. The drag
    # step count is the input stimulus, shared with the baseline run.
    for phase in ("live", "finished"):
        actions += [f"wait-file {markers / (phase + '_go')}", f"touch {markers / (phase + '_start')}",
                    "drag panel:draw_pad 0.24 0.14 to panel:draw_pad 0.78 0.14 then panel:draw_pad 0.44 0.38 steps 45 hold",
                    f"touch {markers / (phase + '_stop')}", f"wait-file {markers / (phase + '_release')}",
                    "release"]
        if phase == "live":
            actions += ["click ui:draw_pad:Clear", f"touch {markers / 'cleared'}"]
    actions += [f"wait-file {markers / 'quit'}", "quit"]
    env.setdefault("CALIPER_FRAME_LOG", str(captures / "frames.tsv"))
    env.update({"CALIPER_AGENT_OFFLINE": "1", "CALIPER_HIDDEN": "1", "CALIPER_TEST_NO_WINDOW": "1",
                "CALIPER_TEST_RUN": "1", "CALIPER_DATA_DIR": str(work / "data"),
                "CALIPER_USER_INSTRUMENTS_DIR": str(work / "user"), "CALIPER_WINDOW_SIZE": "1440x900",
                "CALIPER_RUN_PYTHON": args.python, "CALIPER_MNIST_DATA_DIR": str(Path(args.data_dir).expanduser()),
                "CALIPER_TEST_APPROVALS": str(approvals), "CALIPER_TEST_BLUEPRINT_UI": "; ".join(actions),
                "CALIPER_TEST_BLUEPRINT_UI_SHOTS": str(captures)})
    app_log = work / "app.log"
    demo = work / "data/demos/mnist/workspace"
    deadline = time.monotonic() + args.limit_s
    app = mcp = None
    pids = set()
    with app_log.open("w") as log, (work / "transcript.jsonl").open("w") as transcript, \
            (captures / "observations.jsonl").open("w") as raw:
        try:
            app = subprocess.Popen([str(app_exe), "--hidden", "--api", "--api-port", "0"], env=env,
                                   stdout=log, stderr=subprocess.STDOUT)
            wait_marker(markers / "booted", app, app_log, "Stroke Evidence", deadline)
            api = work / "data/api.json"
            wait_marker(api, app, app_log, "API", deadline)
            mcp = McpClient([str(mcp_exe), "--api-file", str(api)], env)
            mcp.request("initialize", {})
            session = AgentSession(mcp, approvals, transcript)
            run = session.until("running model", lambda: next((r for r in session.runs().values()
                if r.get("attached") and r.get("state") == "running" and (r.get("step") or 0) >= 1), None),
                limit=max(0, deadline - time.monotonic()))
            rid = run["id"]
            pids.update(pids_of(demo / "mnist.py"))

            def observe(phase, motion):
                record = {"phase": phase, "motion": motion, "start_ns": time.time_ns(),
                          "start_mono_ns": time.monotonic_ns(),
                          "run": session.runs().get(rid),
                          "states": session.call("state_get", {"ids": ["draw_evaluation", "draw_updating",
                                                                    "square_size", *PRESENTATION_STATES]}),
                          "panels": {p: session.call("panel_data", {"panel": p}) for p in PANELS}}
                record["end_ns"] = time.time_ns()
                record["end_mono_ns"] = time.monotonic_ns()
                raw.write(json.dumps(record, separators=(",", ":")) + "\n")
                raw.flush()
                return record

            def state_values(record):
                return {state["id"]: state.get("value") for state in record["states"].get("states", [])}

            def identity(record):
                return state_values(record).get("draw_evaluation", "")

            def source(record, panel, slot):
                data = record["panels"][panel].get("data") or {}
                return next((item for item in data.get("bound_sources", []) if item.get("slot") == slot), {})

            def tensor_digest(record, panel, slot):
                data = record["panels"][panel].get("data") or {}
                tensor = (data.get("tensors") or {}).get(slot) or {}
                values = tensor.get("values")
                if values is None or tensor.get("truncated"):
                    return ""
                if panel == "draw_pad" and slot == "eval_result":
                    values = decode_values(values)[785:795].tolist()
                payload = json.dumps(values, sort_keys=True, separators=(",", ":")).encode()
                return hashlib.sha256(payload).hexdigest()

            def complete(record, *, settled=False):
                accepted = identity(record)
                values = state_values(record)
                if not accepted:
                    return False
                if settled and (values.get("draw_updating", True) or
                                any(values.get(name) != accepted for name in PRESENTATION_STATES)):
                    return False
                required = {"conv_layers": ("eval_conv1", "eval_conv2", "eval_probs"),
                            "pool_inspector": ("eval_conv1", "eval_conv2", "eval_pool1", "eval_probs"),
                            "dense_layers": ("eval_conv1", "eval_conv2", "eval_pool1", "eval_fc1",
                                             "eval_fc1_pre", "eval_fc2", "eval_probs")}
                return (all(source(record, panel, slot).get("evaluation_id") == accepted
                            for panel, slots in required.items() for slot in slots)
                        and source(record, "evidence", "eval_reply").get("evaluation_id") == accepted)

            def stroke(phase):
                (markers / (phase + "_go")).touch()
                wait_marker(markers / (phase + "_start"), app, app_log, phase + " start", deadline)
                raw.write(json.dumps({"phase": phase, "event": "start", "wall_ns": time.time_ns(),
                                      "mono_ns": time.monotonic_ns()}) + "\n")
                raw.flush()
                observations = []
                motion_capture = None
                while not (markers / (phase + "_stop")).exists():
                    if time.monotonic() >= deadline or app.poll() is not None:
                        raise Fail(f"{phase} stroke did not finish")
                    sample = observe(phase, True)
                    if (markers / (phase + "_stop")).exists():
                        break
                    observations.append(sample)
                    if not motion_capture and identity(sample) and len({identity(x) for x in observations if identity(x)}) > 1:
                        cap = session.call_raw("capture_frame", {})
                        content = cap.get("structuredContent") or {}
                        encoded = content.get("png_base64") or next((x.get("data") for x in cap.get("content", [])
                            if x.get("type") == "image"), None)
                        if encoded:
                            image = base64.b64decode(encoded)
                            width, height, _, distinct = inspect_png_rgba(image)
                            if width <= 0 or height <= 0 or distinct <= 1:
                                raise Fail(f"{phase}: capture is blank or malformed")
                            path = captures / f"{phase}-{len(observations)}.png"
                            path.write_bytes(image)
                            capture_end = time.time_ns()
                            during_motion = not (markers / (phase + "_stop")).exists()
                            following = observe(phase, not (markers / (phase + "_stop")).exists())
                            record = {"phase": phase, "capture": path.name, "start_ns": sample["end_ns"],
                                      "end_ns": capture_end, "preceding_id": identity(sample),
                                      "following_id": identity(following)}
                            raw.write(json.dumps(record) + "\n")
                            raw.flush()
                            if during_motion:
                                motion_capture = record
                raw.write(json.dumps({"phase": phase, "event": "stop", "wall_ns": time.time_ns(),
                                      "mono_ns": time.monotonic_ns()}) + "\n")
                raw.flush()
                after = observe(phase, False)
                if phase == "live" and (after["run"] or {}).get("state") != "running":
                    raise Fail("training ended before the live stroke completed")
                ids = [identity(x) for x in observations if identity(x)]
                if len(set(ids)) < 2:
                    raise Fail(f"{phase}: prediction did not change during the stroke: {ids}")
                if not motion_capture:
                    raise Fail(f"{phase}: no frame was captured during the stroke")
                predictions = {tensor_digest(x, "draw_pad", "eval_result") for x in observations if identity(x)}
                predictions.discard("")
                if len(predictions) < 2:
                    raise Fail(f"{phase}: prediction data did not change during the stroke")
                conv_ids = {source(x, "conv_layers", "eval_conv1").get("evaluation_id") for x in observations
                            if source(x, "conv_layers", "eval_conv1").get("evaluation_id") == identity(x)}
                conv_ids.discard(None)
                conv_ids.discard("")
                if len(conv_ids) < 2:
                    raise Fail(f"{phase}: correlated activations did not change during the stroke: {conv_ids}")
                evidence = {source(x, "evidence", "eval_reply").get("evaluation_id") for x in observations
                            if source(x, "evidence", "eval_reply").get("evaluation_id") == identity(x)}
                evidence.discard(None)
                evidence.discard("")
                if len(evidence) < 2:
                    raise Fail(f"{phase}: evidence did not change during the stroke: {evidence}")
                for panel, slot in (("conv_layers", "eval_conv1"), ("pool_inspector", "eval_pool1"),
                                    ("dense_layers", "eval_fc2"), ("evidence", "eval_reply")):
                    samples = {tensor_digest(x, panel, slot) for x in observations
                               if identity(x) and source(x, panel, slot).get("evaluation_id") == identity(x)}
                    if len(samples - {""}) < 2:
                        raise Fail(f"{phase}: {panel} did not receive changing values during the stroke")
                while not complete(after, settled=True):
                    if time.monotonic() >= deadline or app.poll() is not None:
                        raise Fail(f"{phase}: the last evaluation did not reach every panel")
                    after = observe(phase, False)
                cap = session.call_raw("capture_frame", {})
                encoded = (cap.get("structuredContent") or {}).get("png_base64") or next(
                    (x.get("data") for x in cap.get("content", []) if x.get("type") == "image"), None)
                if not encoded:
                    raise Fail(f"{phase}: no settled frame")
                image = base64.b64decode(encoded)
                width, height, _, distinct = inspect_png_rgba(image)
                if width <= 0 or height <= 0 or distinct <= 1:
                    raise Fail(f"{phase}: settled capture is blank or malformed")
                (captures / f"{phase}-settled.png").write_bytes(image)
                raw.write(json.dumps({"phase": phase, "capture": f"{phase}-settled.png",
                                      "preceding_id": identity(after), "wall_ns": time.time_ns(),
                                      "mono_ns": time.monotonic_ns()}) + "\n")
                raw.flush()
                (markers / (phase + "_release")).touch()
                return identity(after), after["end_ns"], motion_capture

            live_result = stroke("live")
            wait_marker(markers / "cleared", app, app_log, "clear", deadline)
            session.until("finished model", lambda: (lambda x: x if x.get("state") == "finished"
                          and x.get("step") == DEMO_STEPS else None)(session.runs().get(rid, {})),
                          limit=max(0, deadline - time.monotonic()))
            finished_result = stroke("finished")
            (markers / "quit").touch()
            if app.wait(timeout=CHILD_EXIT_WAIT_S) != 0:
                raise Fail("the app did not exit cleanly")

            # The app logs the panels for each rendered frame after it draws.
            frame_log = Path(env["CALIPER_FRAME_LOG"])
            with frame_log.open(newline="") as frames:
                rows = list(csv.DictReader(frames, delimiter="\t"))
            drags = []
            group = []
            for row in rows + [{}]:
                if row.get("page") == "blueprint" and row.get("mouse_down") == "1":
                    group.append(row)
                    continue
                if group:
                    points = {(r.get("mouse_x"), r.get("mouse_y")) for r in group}
                    panel_sets = [json.loads(r.get("sources") or "{}") for r in group]
                    if len(points) > 1 and any("draw_pad" in panels for panels in panel_sets):
                        changes = [i for i in range(1, len(group))
                                   if (group[i].get("mouse_x"), group[i].get("mouse_y")) !=
                                      (group[i - 1].get("mouse_x"), group[i - 1].get("mouse_y"))]
                        drags.append(group[:changes[-1] + 1])
                    group = []
            if len(drags) != 2:
                raise Fail(f"expected the two recorded drags in the frame log, got {len(drags)}")
            for phase, frame_rows, settled in zip(("live", "finished"), drags, (live_result, finished_result)):
                frames = [json.loads(row.get("sources") or "{}") for row in frame_rows]
                for panel in PANELS:
                    shown = False
                    for frame in frames:
                        state = frame.get(panel) or {}
                        if state.get("shown_step") is not None:
                            shown = True
                        if shown and ((state.get("loading") and not state.get("held"))
                                      or any(state.get(key) for key in ("empty", "partial", "error_card"))):
                            raise Fail(f"{phase}: {panel} lost its complete frame: {state}")
                    if not shown:
                        raise Fail(f"{phase}: {panel} never showed a complete frame during the stroke")
                # Carry the ID of each complete frame. The host logs its state write
                # only when it presents the frame with the corresponding pixels.
                settled_id, settled_ns, capture = settled
                capture_frames = []
                issued = []
                displayed = {panel: "" for panel in PANELS}
                observed = {panel: set() for panel in PANELS}
                for frame_row, frame in zip(frame_rows, frames):
                    pad = frame.get("draw_pad") or {}
                    for request in pad.get("evaluation_requests", []):
                        if request and request not in issued:
                            issued.append(request)
                    if "evaluation_write" in pad:
                        displayed["draw_pad"] = pad["evaluation_write"] or ""
                    for panel in PANELS[1:]:
                        value = frame.get(panel) or {}
                        if "presented_evaluation" in value:
                            displayed[panel] = value["presented_evaluation"] or ""
                    if capture["start_ns"] <= int(frame_row["wall_ns"]) <= capture["end_ns"]:
                        capture_frames.append({"frame": frame_row["frame"], "displayed": dict(displayed)})
                    raw.write(json.dumps({"phase": phase, "event": "frame_association",
                                          "frame": frame_row.get("frame"), "wall_ns": frame_row.get("wall_ns"),
                                          "mouse_x": frame_row.get("mouse_x"), "mouse_y": frame_row.get("mouse_y"),
                                          "requests": list(issued), "displayed": dict(displayed)}) + "\n")
                    for panel, evaluation in displayed.items():
                        if not evaluation:
                            if observed[panel] or len(issued) > 1:
                                raise Fail(f"{phase}: {panel} lost its complete evaluation during the stroke")
                            continue
                        if evaluation not in issued:
                            raise Fail(f"{phase}: {panel} showed an unknown evaluation {evaluation}")
                        observed[panel].add(evaluation)
                        if len(issued) - issued.index(evaluation) - 1 > 1:
                            raise Fail(f"{phase}: {panel} fell more than one request behind")
                if any(len(ids) < 2 for ids in observed.values()):
                    raise Fail(f"{phase}: the rendered panels did not follow multiple evaluations: {observed}")
                raw.write(json.dumps({"phase": phase, "event": "capture_frame_candidates", "png": capture["capture"],
                                      "frames": capture_frames}) + "\n")
                if not capture_frames or any(not all(frame["displayed"].values()) for frame in capture_frames):
                    raise Fail(f"{phase}: the motion capture does not have a complete frame interval")
                # The final ink can queue behind the last moving frame. Collect
                # requests through the settled observation before the test clicks Clear.
                final_requests = list(issued)
                for row in rows:
                    wall_ns = int(row.get("wall_ns") or 0)
                    if int(frame_rows[-1]["wall_ns"]) < wall_ns <= settled_ns:
                        pad = json.loads(row.get("sources") or "{}").get("draw_pad", {})
                        final_requests.extend(pad.get("evaluation_requests", []))
                if not final_requests or final_requests[-1] != settled_id:
                    raise Fail(f"{phase}: the newest evaluation did not settle: {final_requests} vs {settled_id}")
        finally:
            pids.update(pids_of(demo / "mnist.py"))
            if mcp is not None:
                mcp.close()
                stop_proc(mcp.p)
            (markers / "quit").touch()
            if app is not None:
                stop_proc(app)
            for pid in pids:
                if alive(pid):
                    try:
                        os.kill(pid, 15)
                    except ProcessLookupError:
                        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture_dir", nargs="?", default=str(ROOT / "build/stroke-live-captures"))
    parser.add_argument("--app", default=os.environ.get("CALIPER_APP"))
    parser.add_argument("--mcp", default=os.environ.get("CALIPER_MCP"))
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--work", default=str(ROOT / "build/stroke-live-work"))
    parser.add_argument("--limit-s", type=float, default=SUITE_LIMIT_S)
    parser.add_argument("--ctest", action="store_true")
    args = parser.parse_args()
    try:
        drive(args)
    except Skip as exc:
        print(f"caliper_stroke_evidence_live_pen_acceptance skipped: {exc}")
        return 1 if os.environ.get("CALIPER_REQUIRE_GPU") == "1" else (SKIP_CODE if args.ctest else 2)
    except Fail as exc:
        print(f"caliper_stroke_evidence_live_pen_acceptance FAILED: {exc}", file=sys.stderr)
        return 1
    print("caliper_stroke_evidence_live_pen_acceptance passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
